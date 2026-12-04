"""Action (t, 0, 0) RoPE on the video's physical clock (Cosmos3 convention).

The Wan VAE compresses time by four. A 16 FPS reference therefore represents
four RoPE time units per second, NOT sixteen action tokens per second. No
learned parameters or checkpoint keys are introduced here.
"""

import math

import torch


def _batch_values(value, *, name, batch_size, device, positive=False):
    value = torch.as_tensor(value, dtype=torch.float64, device=device)
    if value.ndim > 1 or value.numel() not in (1, batch_size):
        raise ValueError(f'{name} must be a scalar or [B] with B={batch_size}')
    value = value.reshape(-1).expand(batch_size)
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f'{name} must be finite')
    if positive and not bool((value > 0).all()):
        raise ValueError(f'{name} must be positive')
    return value


def build_action_physical_rope(
    action_fps,
    *,
    batch_size,
    seq_len,
    video_freqs,
    action_head_dim,
    device,
    base_fps=16.0,
    temporal_compression_factor=4.0,
    start_frame_offset=1.0,
):
    """Return [B, H, 1, head_dim/2] complex rotations in the VIDEO axis layout.

    Action j represents the transition to frame j+1 by default, as in
    LoadEgoRootLatent and Cosmos3. Set start_frame_offset=0 for a sequence
    that includes the observation at t=0. Both FPS and offset may be [B].
    ``video_freqs`` is the unexpanded (T, H, W) cache from the video DiT;
    taking its unit-time phase preserves its exact frequency basis/theta.
    """
    for name, value in (('batch_size', batch_size), ('seq_len', seq_len),
                        ('action_head_dim', action_head_dim)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    for name, value in (('base_fps', base_fps),
                        ('temporal_compression_factor', temporal_compression_factor)):
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if not isinstance(video_freqs, (tuple, list)) or len(video_freqs) != 3:
        raise ValueError('physical action RoPE requires video (T, H, W) frequency caches')
    if any(not isinstance(axis, torch.Tensor) or axis.ndim != 2
           or not axis.is_complex() or axis.shape[0] < 2 or axis.shape[1] < 1
           for axis in video_freqs):
        raise ValueError('video frequency caches must be 2-D complex tensors with >=2 rows')
    if 2 * sum(axis.shape[-1] for axis in video_freqs) != action_head_dim:
        raise ValueError('video/action attention head dimensions must match for shared RoPE')

    fps = _batch_values(action_fps, name='action_fps', batch_size=batch_size,
                        device=device, positive=True)
    offsets = _batch_values(start_frame_offset, name='start_frame_offset',
                            batch_size=batch_size, device=device)
    positions = (torch.arange(seq_len, device=device, dtype=torch.float64)[None, :]
                 + offsets[:, None]) * (
                     float(base_fps) / float(temporal_compression_factor) / fps[:, None])

    # Wan's cached unit-time angles are in [0, 1], safely inside angle's branch.
    temporal_basis = torch.angle(video_freqs[0][1].to(device=device)).double()
    angles = positions[..., None] * temporal_basis
    temporal = torch.polar(torch.ones_like(angles), angles).to(video_freqs[0].dtype)
    spatial = torch.ones(
        batch_size, seq_len, video_freqs[1].shape[-1] + video_freqs[2].shape[-1],
        device=device, dtype=temporal.dtype,
    )
    return torch.cat((temporal, spatial), dim=-1).unsqueeze(2)
