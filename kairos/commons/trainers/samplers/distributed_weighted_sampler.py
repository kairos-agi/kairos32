import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler


class DistributedWeightedSampler(DistributedSampler):
    """Distributed weighted sampler (with replacement).

    Reads a per-index weight vector ``dataset.sample_weights`` and draws a
    global multinomial sequence of length ``total_size`` using a generator
    seeded by ``seed + epoch`` (identical across ranks), then partitions it by
    rank so every rank consumes a disjoint slice. This keeps DDP behavior
    correct (no overlap, balanced count) while honoring arbitrary sample
    weights -- unlike ``torch.utils.data.WeightedRandomSampler`` which is not
    distributed-aware.
    """

    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()

        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )

        weights = getattr(dataset, "sample_weights", None)
        assert weights is not None, (
            "DistributedWeightedSampler requires `dataset.sample_weights`; "
            "did you set balance=dict(mode=...) on the dataset config?"
        )
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        assert self.weights.numel() == len(dataset), (
            f"sample_weights length {self.weights.numel()} != dataset length {len(dataset)}"
        )
        # multinomial requires non-negative weights with positive sum
        assert torch.all(self.weights >= 0), "sample_weights must be non-negative"
        assert float(self.weights.sum()) > 0, "sample_weights must have a positive sum"

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        # Same global draw on every rank, then take this rank's interleaved slice.
        draw = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=g
        )
        indices = draw[self.rank : self.total_size : self.num_replicas].tolist()
        assert len(indices) == self.num_samples
        return iter(indices)
