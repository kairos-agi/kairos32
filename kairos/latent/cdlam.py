# SPDX-License-Identifier: Apache-2.0
"""Latent actions from video with the public CD-LAM Stage-1 model, exactly as for Kairos pre-training.

Kairos was pre-trained to co-denoise robot actions together with *latent actions*: a 32-D code of
the visual change between two video frames, produced by the CD-LAM latent action model
(https://github.com/yufanwei/CD-LAM, weights https://huggingface.co/yufanwei/CD-LAM). To post-train
with co-denoising, the same latents are extracted from your videos with the same model, preprocessing
and frame pairing:

* model: CD-LAM Stage-1 (``models/lam/model.pt`` at HF revision ``2a02c07f…``), FP32, deterministic
  ``z_mu`` of the encoder (no sampling);
* preprocessing: the official two-stage CD-LAM resize: center crop to 4:3, 480x640 uint8, 240x320 uint8,
  then [0, 1] (``cdlam_video_preprocess.py``, a pinned copy of the CD-LAM code). Portrait videos are rejected;
* frame pairs, one latent row per video frame (row ``i`` belongs to frame ``i``):
  - fps <= 40: row 0 = (f0, f0), row i = (f[i-1], f[i]);
  - fps > 40 ("stride 2"): row 0 = (f0, f0), rows 2m-1 and 2m = (f[2m-2], f[2m]); when f[2m] does not
    exist the last row falls back to (f[K-2], f[K-1]). Training reads only even rows of such files.

Output of :func:`extract_video_latents`: float32 array ``[K, 32]`` for a video of ``K`` frames.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
import torch.nn as nn

from .lam_model import LatentActionModel

HF_REPO = 'yufanwei/CD-LAM'
HF_REVISION = '2a02c07f4f5d1b731e0cf4e4fa1b9767ed592c1f'
CKPT_RELPATH = 'models/lam/model.pt'
CKPT_BYTES = 2839525895
CKPT_SHA256 = '084f9b1ad1e09926c217a0fe7668e672f2e93b89314a4ff18eeed20b6b5cb6ee'
LATENT_DIM = 32
STRIDE2_FPS_THRESHOLD = 40.0
_ARCH = dict(in_dim=3, model_dim=1024, latent_dim=LATENT_DIM, patch_size=16, enc_blocks=24, dec_blocks=24,
             num_heads=16, dropout=0.0)
_EXPECTED_TENSORS = 839


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class _Holder(nn.Module):
    """Keeps the parameter names of the released checkpoint (``lam.*``)."""

    def __init__(self):
        super().__init__()
        self.lam = LatentActionModel(**_ARCH)


def load_cdlam(ckpt_path: str, device: str = 'cuda', verify: bool = True) -> LatentActionModel:
    """Load CD-LAM Stage-1 in FP32. With ``verify`` the file must be the exact pinned release."""
    path = Path(ckpt_path)
    if verify:
        if path.stat().st_size != CKPT_BYTES or _sha256(path) != CKPT_SHA256:
            raise ValueError(f'{path} is not CD-LAM Stage-1 {HF_REPO}@{HF_REVISION} (size/sha256 mismatch); '
                             'latents from another checkpoint do not match what Kairos was trained with')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get('model'), dict):
        raise ValueError('expected a CD-LAM inference checkpoint with payload["model"]')
    state = {k: v for k, v in payload['model'].items() if torch.is_tensor(v)}
    state = {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in state.items()}
    state = {(k[len('model.'):] if k.startswith('model.') else k): v for k, v in state.items()}
    state = {(k if k.startswith('lam.') else 'lam.' + k): v for k, v in state.items() if not k.startswith('centerer.')}
    holder = _Holder()
    missing, unexpected = holder.load_state_dict(state, strict=False)
    if missing or unexpected or len(state) != _EXPECTED_TENSORS:
        raise RuntimeError(f'CD-LAM load mismatch: {len(state)} tensors, missing {missing[:5]}, unexpected {unexpected[:5]}')
    return holder.lam.to(device=device, dtype=torch.float32).eval()


# ---------------------------------------------------------------------------- preprocessing
def _pinned_preprocess():
    path = Path(__file__).with_name('cdlam_video_preprocess.py')
    spec = importlib.util.spec_from_file_location('kairos_cdlam_video_preprocess', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PRE = None


def preprocess(frames: np.ndarray) -> torch.Tensor:
    """uint8 RGB [T, H, W, 3] -> float32 [T, 240, 320, 3] in [0, 1] (official CD-LAM two-stage resize)."""
    global _PRE
    if _PRE is None:
        _PRE = _pinned_preprocess()
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f'expected uint8 [T, H, W, 3], got {frames.shape} {frames.dtype}')
    if frames.shape[1] > frames.shape[2]:
        raise ValueError(f'portrait video {frames.shape[2]}x{frames.shape[1]} is not supported by CD-LAM preprocessing')
    lam_u8 = _PRE.official_lam_video_from_wm(_PRE.official_wm_video_from_raw(frames))
    return torch.from_numpy(np.ascontiguousarray(lam_u8)).float().div_(255.0)


# ---------------------------------------------------------------------------- frame pairs
def uses_stride2(fps: float) -> bool:
    return math.isfinite(float(fps)) and float(fps) > STRIDE2_FPS_THRESHOLD


def pair_of_row(i: int, k: int, stride2: bool) -> tuple[int, int]:
    """Frames (left, right) encoded into latent row ``i`` of a ``k``-frame video."""
    if i == 0:
        return 0, 0
    if not stride2:
        return i - 1, i
    left = 2 * ((i - 1) // 2)
    right = left + 2
    if right >= k:
        return k - 2, k - 1
    return left, right


# ---------------------------------------------------------------------------- video
def iter_video_frames(path: str, chunk: int = 64) -> Iterator[np.ndarray]:
    """Decode a video with PyAV (RGB24), yielding chunks of uint8 [n, H, W, 3] frames in order."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'FRAME'
        buf = []
        for frame in container.decode(stream):
            buf.append(frame.to_ndarray(format='rgb24'))
            if len(buf) == chunk:
                yield np.stack(buf)
                buf = []
        if buf:
            yield np.stack(buf)


def video_fps(path: str) -> float:
    import av
    with av.open(str(path)) as container:
        rate = container.streams.video[0].average_rate
        return float(rate) if rate else float('nan')


@torch.inference_mode()
def _encode(model: LatentActionModel, pairs: torch.Tensor, batch_size: int, device: str) -> np.ndarray:
    out = []
    for c in pairs.split(batch_size, dim=0):
        z = model.encode(c.to(device=device, dtype=torch.float32))['z_mu']
        out.append(z.reshape(c.shape[0], LATENT_DIM).float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def extract_video_latents(model: LatentActionModel, frames_chunks: Iterable[np.ndarray], fps: float,
                          batch_size: int = 32, device: str = 'cuda') -> np.ndarray:
    """[K, 32] latents for a whole video given its frames in order (uint8 RGB chunks)."""
    stride2 = uses_stride2(fps)
    if not stride2:
        rows, prev = [], None
        for raw in frames_chunks:
            cur = preprocess(raw)
            left = torch.cat([cur[:1] if prev is None else prev, cur[:-1]], 0)
            rows.append(_encode(model, torch.stack([left, cur], 1), batch_size, device))
            prev = cur[-1:]
        if not rows:
            raise ValueError('video has no frames')
        return np.concatenate(rows)
    frames = torch.cat([preprocess(raw) for raw in frames_chunks])  # stride 2 needs random access; episodes are short
    k = len(frames)
    if k == 0:
        raise ValueError('video has no frames')
    schedule = [pair_of_row(i, k, True) for i in range(k)]
    unique = sorted(set(schedule))
    pairs = torch.stack([torch.stack([frames[a], frames[b]]) for a, b in unique])
    z = dict(zip(unique, _encode(model, pairs, batch_size, device)))
    return np.stack([z[p] for p in schedule]).astype(np.float32)
