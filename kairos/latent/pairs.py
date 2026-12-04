# SPDX-License-Identifier: Apache-2.0
"""Pair a training window with its CD-LAM latent tokens (co-denoising targets).

A window that observes frame ``t`` and predicts actions for frames ``t+1 … t+H`` gets the latent
rows of the same frames (``row = frame``, see ``kairos/latent/cdlam.py``), normalized to [-1, 1]
with the q01/q99 stats of its dataset. Rows that do not exist, row 0 (no motion), odd rows of
stride-2 files and non-finite rows are masked out; a window without any valid row is trained as
plain action prediction. This is the layout and normalization of Kairos pre-training.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


class LatentQStats:
    """q01/q99 linear normalization to [-1, 1] with clipping (zero-width dimensions map to 0)."""

    def __init__(self, path: str):
        payload = json.loads(Path(path).read_text())
        self.q01 = np.asarray(payload['q01'], np.float64)
        self.q99 = np.asarray(payload['q99'], np.float64)
        scale = self.q99 - self.q01
        self.zero = np.flatnonzero(scale == 0)
        scale[scale == 0] = 1.0
        self.scale = scale

    def normalize(self, x: np.ndarray) -> np.ndarray:
        out = 2.0 * (x - self.q01) / self.scale - 1.0
        if len(self.zero):
            out[..., self.zero] = 0.0
        return np.clip(out, -1.0, 1.0).astype(np.float32)


@lru_cache(maxsize=16)
def _stats(path: str) -> LatentQStats:
    return LatentQStats(path)


@lru_cache(maxsize=64)
def _load(path: str):
    return np.load(path, allow_pickle=False) if os.path.isfile(path) else None


def latent_tokens(npy_path: str, stats_path: str, start: int, horizon: int, stride: int = 1, dim: int = 32):
    """co-denoise fields for the window observing frame ``start`` (tokens for frames start+1 .. start+horizon)."""
    latent = np.zeros((horizon, dim), np.float32)
    mask = np.zeros((horizon, dim), bool)
    raw = _load(str(npy_path))
    valid = False
    if raw is not None:
        if raw.ndim != 2 or raw.shape[1] != dim:
            raise ValueError(f'{npy_path}: latent shape {raw.shape}, expected [K, {dim}]')
        idx = np.arange(start + 1, start + horizon + 1)
        inside = (idx >= stride) & (idx < raw.shape[0])
        if stride == 2:
            inside &= idx % 2 == 0
        picked = raw[np.clip(idx, 0, raw.shape[0] - 1)].astype(np.float64)
        ok = inside & np.isfinite(picked).all(axis=1)
        if ok.any():
            normed = _stats(str(stats_path)).normalize(np.where(np.isfinite(picked), picked, 0.0))
            latent = np.where(ok[:, None], normed, 0.0).astype(np.float32)
            mask = np.repeat(ok[:, None], dim, axis=1)
            valid = True
    return dict(co_latent_action=torch.from_numpy(np.ascontiguousarray(latent)), co_latent_mask=torch.from_numpy(mask),
                co_latent_valid=torch.tensor(valid))
