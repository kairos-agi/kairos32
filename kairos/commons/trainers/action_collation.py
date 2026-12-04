"""Opt-in action batch contract; never repairs or replaces sample data."""

from collections.abc import Mapping

from .bucket_action_metadata import (
    assert_homogeneous_action_bucket,
    validate_action_bucket_sample,
)


def _video_shape(video):
    shape = getattr(video, 'shape', None)
    if shape is not None:
        return tuple(int(value) for value in shape)
    if isinstance(video, (list, tuple)) and video:
        shapes = []
        for frame in video:
            shape = getattr(frame, 'shape', None)
            if shape is not None:
                shapes.append(tuple(int(value) for value in shape))
            else:
                size = getattr(frame, 'size', None)
                shapes.append(tuple(size) if isinstance(size, tuple) else None)
        if any(shape != shapes[0] for shape in shapes[1:]):
            raise ValueError('video frames within one sample have different shapes')
        return (len(video), shapes[0])
    raise ValueError('action batches require a non-empty video sequence')


def prepare_action_collation(data):
    """Return samples and optional canonical key, leaving legacy batches intact."""
    had_nested_samples = any(isinstance(item, (list, tuple)) for item in data)
    flat = []
    for item in data:
        flat.extend(item if isinstance(item, (list, tuple)) else [item])
    layouts = {item.get('uas_version') for item in flat if isinstance(item, Mapping)}
    if 'uas_wholebody_20260910' in layouts and len(layouts) != 1:
        raise ValueError('cannot mix whole-body and legacy/unversioned UAS slots in one batch')
    enabled = any(isinstance(item, Mapping) and 'action_bucket_key' in item
                  for item in flat)
    if not enabled:
        # Video-only DatasetRelease tokens intentionally return one list of
        # already assembled samples.  Flatten that outer DataLoader singleton
        # here; action batches remain unchanged because they are not nested.
        return (flat if had_nested_samples else data), None
    if not flat or any(not isinstance(item, Mapping) for item in flat):
        raise ValueError('action bucket batches must contain non-empty mapping samples')
    key = assert_homogeneous_action_bucket(flat)
    required = {'video', 'prompt', 'robot_action', 'robot_action_mask'}
    if key.action_supervision_type != 'latent':
        required.update(('robot_state', 'robot_state_mask'))
    common = set(flat[0])
    shapes = []
    for item in flat:
        common.intersection_update(item)
        missing = [field for field in required if item.get(field) is None]
        if missing:
            raise ValueError(f'{key.short()} missing required action fields: {missing}')
        validate_action_bucket_sample(item, key)
        action_shape = tuple(item['robot_action'].shape)
        if len(action_shape) != 2 or action_shape[0] != key.action_chunk_size:
            raise ValueError(f'robot_action must have shape [H, D] for {key.short()}')
        if tuple(item['robot_action_mask'].shape) != action_shape:
            raise ValueError(f'robot_action_mask shape mismatch for {key.short()}')
        shapes.append(_video_shape(item['video']))
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ValueError(f'mixed video shapes in action batch: {shapes}')
    # Physical clock fields must never disappear through source-local key
    # intersection. A mixed domain may contain different actual FPS values.
    for field in ('video_fps', 'vae_input_fps', 'action_input_fps',
                  'action_start_frame_offset'):
        if any(field in item for item in flat) and field not in common:
            raise ValueError(f'incomplete physical-time metadata in action batch: {field}')
    # Progress fields are optional per source. Keep them when any sample has
    # them; a source that does not emit one contributes None instead of
    # deleting the column for the whole batch.
    progress_fields = (
        'sample_duration_sec', 'caption_node_level', 'sample_data_domain',
    )
    rows = []
    for item in flat:
        row = {name: item[name] for name in item if name in common}
        for field in progress_fields:
            if any(field in sample for sample in flat):
                row[field] = item.get(field)
        rows.append(row)
    return rows, key


def canonicalize_action_batch(result, key):
    """Make only bucket/domain identity scalar; keep physical rates per sample."""
    values = dict(
        action_bucket_key=key,
        action_domain=key.action_supervision_type,
        action_supervision_type=key.action_supervision_type,
        action_bucket_fps=key.fps,
        fps=key.fps,
        action_chunk_size=key.action_chunk_size,
        video_input_frames=key.video_input_frames,
    )
    result.update(values)
    return set(values)
