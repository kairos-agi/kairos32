# SPDX-License-Identifier: Apache-2.0
"""Pinned copy of yufanwei/CD-LAM@aa1e2c33367e561d1387c33fac801e9e73893af8
third_party/acwm_overlay/lamwm_pipline/src/video_preprocess.py (spatial helpers only).

Kept as the golden reference for CD-LAM two-stage uint8 crop/resize.
Do not edit to "improve" interpolation; tests compare against this file.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

OFFICIAL_WM_HW: tuple[int, int] = (480, 640)
OFFICIAL_LAM_HW: tuple[int, int] = (240, 320)
OFFICIAL_ASPECT: float = OFFICIAL_WM_HW[1] / OFFICIAL_WM_HW[0]


def _as_uint8_rgb(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected (T,H,W,3) RGB video, got shape={frames.shape}")
    if frames.dtype == np.uint8:
        return np.ascontiguousarray(frames)
    return np.clip(frames, 0, 255).astype(np.uint8, copy=False)


def center_crop_to_aspect(
    frames: np.ndarray, aspect: float = OFFICIAL_ASPECT
) -> np.ndarray:
    frames = _as_uint8_rgb(frames)
    h, w = frames.shape[1:3]
    if w / h > aspect:
        target_h = h
        target_w = int(h * aspect)
    elif w / h < aspect:
        target_h = int(w / aspect)
        target_w = w
    else:
        target_h = h
        target_w = w
    h0 = (h - target_h) // 2
    w0 = (w - target_w) // 2
    return np.ascontiguousarray(frames[:, h0 : h0 + target_h, w0 : w0 + target_w])


def resize_uint8_video(frames: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    frames = _as_uint8_rgb(frames)
    h, w = int(hw[0]), int(hw[1])
    if frames.shape[1] == h and frames.shape[2] == w:
        return np.ascontiguousarray(frames)
    t = torch.from_numpy(frames).permute(0, 3, 1, 2)
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return t.clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()


def official_wm_video_from_raw(
    raw_frames: np.ndarray,
    wm_hw: Tuple[int, int] = OFFICIAL_WM_HW,
) -> np.ndarray:
    return resize_uint8_video(center_crop_to_aspect(raw_frames), wm_hw)


def official_lam_video_from_wm(
    wm_frames: np.ndarray,
    lam_hw: Tuple[int, int] = OFFICIAL_LAM_HW,
) -> np.ndarray:
    return resize_uint8_video(wm_frames, lam_hw)


def official_lam_video_from_raw(
    raw_frames: np.ndarray,
    lam_hw: Tuple[int, int] = OFFICIAL_LAM_HW,
    wm_hw: Tuple[int, int] = OFFICIAL_WM_HW,
) -> np.ndarray:
    wm = official_wm_video_from_raw(raw_frames, wm_hw=wm_hw)
    return official_lam_video_from_wm(wm, lam_hw=lam_hw)
