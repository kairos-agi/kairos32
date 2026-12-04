"""Canonical metadata contract for latent-to-real action training.

The sampler must know the temporal/action profile before a sample is loaded.
This module therefore contains only small, dataset-agnostic helpers.  Dataset
adapters may expose either an :class:`ActionBucketKey`, a mapping with the
canonical fields, or one of the documented aliases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import inspect
from typing import Any, Callable, Mapping, Sequence


def normalize_action_domain(value: Any) -> str:
    """Normalize the action supervision name used by the curriculum.

    ``latent`` is kept distinct from real robot and hand tracking labels.  A
    few aliases are accepted so old configs do not silently create separate
    buckets (for example ``real_robot`` and ``robot_real``).
    """

    domain = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "latent_action": "latent",
        "latentaction": "latent",
        "robot": "robot_real",
        "real": "robot_real",
        "real_robot": "robot_real",
        "robot_action": "robot_real",
        "handmesh": "handmesh_real",
        "hand_mesh": "handmesh_real",
        "real_handmesh": "handmesh_real",
        "handmesh_action": "handmesh_real",
        # Ego whole-body leaves share the HandMesh curriculum stream; ratios
        # stay robot/handmesh as before (no separate ego_wholebody mass).
        "ego_wholebody": "handmesh_real",
        "ego_wholebody_real": "handmesh_real",
    }
    domain = aliases.get(domain, domain)
    if not domain:
        raise ValueError("action supervision domain must not be empty")
    return domain


@dataclass(frozen=True, order=True)
class ActionBucketKey:
    """Exact identity of a homogeneous training batch.

    A batch may contain samples only when all four fields match exactly:
    action supervision domain, source FPS, action chunk size, and model video
    input frame count.  Resolution is intentionally not part of UAS bucketing;
    existing visual samplers can still add that constraint independently.
    """

    action_supervision_type: str
    fps: int
    action_chunk_size: int
    video_input_frames: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "action_supervision_type",
            normalize_action_domain(self.action_supervision_type),
        )
        for name in ("fps", "action_chunk_size", "video_input_frames"):
            raw = getattr(self, name)
            try:
                value = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be integer-like, got {raw!r}") from exc
            if isinstance(raw, float) and raw != value:
                raise ValueError(f"{name} must be integer-like, got {raw!r}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
            object.__setattr__(self, name, value)

    def as_tuple(self) -> tuple[str, int, int, int]:
        return (
            self.action_supervision_type,
            self.fps,
            self.action_chunk_size,
            self.video_input_frames,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def short(self) -> str:
        return (
            f"{self.action_supervision_type}@{self.fps}fps"
            f"/h{self.action_chunk_size}/v{self.video_input_frames}"
        )


_DOMAIN_FIELDS = (
    "action_supervision_type",
    "action_domain",
    "action_data_type",
    "supervision_type",
    "data_type",
)
# ``source_fps`` is the native video/annotation rate and must remain
# independent from the canonical action-bucket rate.  New adapters should
# expose ``action_bucket_fps`` (or ``fps``); retain the older aliases
# for compatibility with existing configs.
_FPS_FIELDS = ("action_bucket_fps", "fps", "action_fps", "source_fps")
_CHUNK_FIELDS = ("action_chunk_size", "chunk_size", "action_horizon")
_VIDEO_FIELDS = (
    "video_input_frames",
    "video_frames",
    "input_frames",
    "video_frame_count",
)


def _first(mapping: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        value = mapping.get(name)
        if value is not None:
            return value
    return None


def _mapping_from(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        # Common pipeline nesting.  Merge nested values over the outer map so
        # a sample can carry both ``uas_metadata`` and a few top-level fields.
        result = dict(value)
        for nested_name in ("action_bucket_key", "action_bucket", "bucket_metadata", "uas_metadata"):
            nested = value.get(nested_name)
            if isinstance(nested, Mapping):
                result.update(nested)
        return result
    metadata = getattr(value, "metadata", None)
    if isinstance(metadata, Mapping):
        return _mapping_from(metadata)
    raise TypeError(
        "action bucket metadata must be a mapping, ActionBucketKey, "
        "or an object exposing .metadata"
    )


def make_action_bucket_key(value: Any) -> ActionBucketKey:
    """Convert a key/sample/config mapping to the canonical dataclass."""

    if isinstance(value, ActionBucketKey):
        return value
    if hasattr(value, "action_bucket_key"):
        nested_key = getattr(value, "action_bucket_key")
        if nested_key is not value:
            return make_action_bucket_key(nested_key)
    mapping = _mapping_from(value)
    domain = _first(mapping, _DOMAIN_FIELDS)
    fps = _first(mapping, _FPS_FIELDS)
    chunk = _first(mapping, _CHUNK_FIELDS)
    frames = _first(mapping, _VIDEO_FIELDS)
    missing = [
        name
        for name, item in (
            ("action_supervision_type", domain),
            ("fps", fps),
            ("action_chunk_size", chunk),
            ("video_input_frames", frames),
        )
        if item is None
    ]
    if missing:
        raise KeyError("missing action bucket metadata: " + ", ".join(missing))
    return ActionBucketKey(domain, fps, chunk, frames)


def attach_action_bucket_metadata(sample: Any, key: ActionBucketKey) -> Any:
    """Attach canonical fields to a sample without mutating its source object."""

    if isinstance(sample, Mapping):
        result = dict(sample)
        existing_domain = _first(sample, _DOMAIN_FIELDS)
        if existing_domain is not None and normalize_action_domain(existing_domain) != key.action_supervision_type:
            raise ValueError(f'sample action domain {existing_domain!r} conflicts with bucket {key.short()}')
        result.update(key.as_dict())
        # Keep the nested key JSON/default-collate friendly.  A dataclass here
        # would make PyTorch's default_collate reject otherwise ordinary dict
        # samples before a custom action collate can normalize the fields.
        result["action_bucket_key"] = key.as_dict()
        return result
    if isinstance(sample, list):
        return [attach_action_bucket_metadata(item, key) for item in sample]
    if isinstance(sample, tuple):
        return tuple(attach_action_bucket_metadata(item, key) for item in sample)
    # Non-mapping samples are returned unchanged; the sampler still enforces
    # their key.  This keeps the wrapper usable with tensor-only datasets.
    return sample


def assert_homogeneous_action_bucket(samples: Sequence[Any]) -> ActionBucketKey:
    """Validate that every sample in a collated batch has the same key."""

    if not samples:
        raise ValueError("cannot validate an empty action batch")
    keys = [make_action_bucket_key(item) for item in samples]
    first = keys[0]
    if any(item != first for item in keys[1:]):
        values = ", ".join(item.short() for item in keys)
        raise ValueError("mixed action buckets in batch: " + values)
    return first


def _sequence_length_candidates(value: Any) -> set[int]:
    """Return plausible temporal lengths without importing torch/numpy.

    Samples arrive here before the project collator converts arrays/tensors.
    Supporting both ``len`` and ``.shape`` keeps this validator independent of
    the concrete video/action backend while still catching a stale bucket
    specification early.
    """

    candidates: set[int] = set()
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            dims = [int(dim) for dim in shape]
        except (TypeError, ValueError):
            dims = []
        if dims:
            candidates.add(dims[0])
            if len(dims) >= 2:
                candidates.add(dims[1])
                candidates.add(dims[-2])
    try:
        candidates.add(len(value))
    except (TypeError, ValueError):
        pass
    return {value for value in candidates if value > 0}


def validate_action_bucket_sample(sample: Mapping[str, Any], key: ActionBucketKey) -> None:
    """Validate temporal dimensions against the sampler's canonical key.

    The sampler is intentionally metadata-only, so this is the final guard
    against a misconfigured dataset adapter claiming the wrong FPS/chunk or
    video profile.  It runs on each raw sample immediately before collation.
    """

    if not isinstance(sample, Mapping):
        raise TypeError(
            "action bucket samples must be mappings so action/video lengths "
            f"can be validated, got {type(sample).__name__}"
        )
    action = sample.get("robot_action")
    if action is None:
        raise ValueError(
            f"sample for {key.short()} has no robot_action; action buckets "
            "require an action tensor and mask"
        )
    action_lengths = _sequence_length_candidates(action)
    if key.action_chunk_size not in action_lengths:
        raise ValueError(
            f"robot_action temporal length mismatch for {key.short()}: "
            f"candidates={sorted(action_lengths)}"
        )
    video = sample.get("video")
    if video is None:
        raise ValueError(f"sample for {key.short()} has no video")
    video_lengths = _sequence_length_candidates(video)
    if key.video_input_frames not in video_lengths:
        raise ValueError(
            f"video temporal length mismatch for {key.short()}: "
            f"candidates={sorted(video_lengths)}"
        )


class ActionBucketMetadataDataset:
    """Lightweight dataset wrapper that annotates loaded samples.

    The wrapper deliberately does not subclass ``torch.utils.data.Dataset`` so
    importing metadata helpers does not import torch.  It implements the
    Dataset protocol and can be passed directly to PyTorch DataLoader.  A
    constant key, a per-index sequence/mapping, or a callable may be used.
    """

    def __init__(
        self,
        dataset: Any,
        bucket_key: Any = None,
        bucket_keys: Any = None,
        key_fn: Callable[[Any, Any], Any] | Callable[[Any], Any] | None = None,
    ) -> None:
        if bucket_key is not None and bucket_keys is not None:
            raise ValueError("pass only one of bucket_key and bucket_keys")
        self.dataset = dataset
        self._constant_key = (
            make_action_bucket_key(bucket_key) if bucket_key is not None else None
        )
        self._bucket_keys = bucket_keys
        self._key_fn = key_fn
        self._key_fn_takes_dataset = None
        if key_fn is not None:
            try:
                inspect.signature(key_fn).bind(object(), object())
            except TypeError:
                self._key_fn_takes_dataset = False
            except (ValueError, AttributeError):
                # Some extension callables do not expose a signature.  Treat
                # them as the documented two-argument form and let genuine
                # callback errors propagate unchanged.
                self._key_fn_takes_dataset = True
            else:
                self._key_fn_takes_dataset = True

    def __len__(self) -> int:
        return len(self.dataset)

    def _key_for(self, index: Any) -> ActionBucketKey:
        if self._constant_key is not None:
            return self._constant_key
        if self._key_fn is not None:
            if self._key_fn_takes_dataset:
                value = self._key_fn(self.dataset, index)
            else:
                value = self._key_fn(index)  # type: ignore[misc]
            return make_action_bucket_key(value)
        values = self._bucket_keys
        if callable(values):
            return make_action_bucket_key(values(index))
        if isinstance(values, Mapping):
            return make_action_bucket_key(values[index])
        if values is not None:
            return make_action_bucket_key(values[index])
        getter = getattr(self.dataset, "get_action_bucket_key", None)
        if callable(getter):
            return make_action_bucket_key(getter(index))
        constant = getattr(self.dataset, "action_bucket_key", None)
        if constant is not None:
            return make_action_bucket_key(constant)
        raise KeyError(f"no action bucket metadata for index {index!r}")

    def get_action_bucket_key(self, index: Any) -> ActionBucketKey:
        return self._key_for(index)

    def __getitem__(self, index: Any) -> Any:
        item = self.dataset[index]
        return attach_action_bucket_metadata(item, self._key_for(index))


ActionBucketDataset = ActionBucketMetadataDataset


__all__ = [
    "ActionBucketKey",
    "ActionBucketMetadataDataset",
    "ActionBucketDataset",
    "normalize_action_domain",
    "make_action_bucket_key",
    "attach_action_bucket_metadata",
    "assert_homogeneous_action_bucket",
    "validate_action_bucket_sample",
]
