"""Use training's whole-body quantile transforms and dataset-specific stats."""
import hashlib
import json
from pathlib import Path
from evaluation.slots import CONTRACTS

def checkpoint_normalization(checkpoint):
    from evaluation.tos_run_contract import normalization_binding
    return normalization_binding(checkpoint)

def normalization_identity(checkpoint):
    payload=checkpoint_normalization(checkpoint)
    return (payload['identity']+(':'+payload['conditioning_sha256'] if 'conditioning' in payload else '')) if payload else 'legacy'


class TrainingNormalizer:
    def __init__(self, training_root, benchmark, checkpoint=None):
        from kairos.datasets.uas_wholebody.stats import normalize_q1_q99, denormalize_q1_q99, STATS_VERSION
        self.contract = CONTRACTS[benchmark]
        binding = checkpoint_normalization(checkpoint)
        self.path = Path(binding['benchmarks'][benchmark]['path'])
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.stats = json.loads(self.path.read_text())
        if self.stats.get('version') != STATS_VERSION:
            raise ValueError(f'Unsupported normalization layout in {self.path}')
        self.normalize = normalize_q1_q99
        self.denormalize = denormalize_q1_q99

    def state(self, values):
        import numpy as np
        values = np.asarray(values, np.float32)
        mask = np.broadcast_to(self.contract.mask('state'), values.shape).copy()
        return self.normalize(values, self.stats['state'], mask), mask

    def action(self, values):
        import numpy as np
        values = np.asarray(values, np.float32)
        mask = np.broadcast_to(self.contract.mask('action'), values.shape).copy()
        # The neural head predicts all 256 coordinates. Training's validator
        # requires inactive coordinates to be zero before inverse scaling.
        values = np.where(mask, values, 0.0)
        return self.denormalize(values, self.stats['action'], mask), mask
