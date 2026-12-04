# SPDX-License-Identifier: Apache-2.0
"""Training-compatible antialiased tensor resize and edge padding."""
import time
import torch
from torchvision.transforms import functional as F

class Video_Resize_To_Target_WH():
    def __init__(self, keep_ratio: bool = False, padding_mode: str = "edge"):
        # keep_ratio=False stretches to the target size (mode 2); True keeps the aspect ratio and pads
        # (replicate / edge).
        self.keep_ratio = bool(keep_ratio)
        self.padding_mode = str(padding_mode)

    def __call__(self, results):
        t0 = time.time()
        target_resize_wh = results.pop('target_resize_wh')
        assert len(target_resize_wh) == 2
        target_w, target_h = int(target_resize_wh[0]), int(target_resize_wh[1])
        size = [target_h, target_w]  # H,W for F.resize

        video_frames = results['video_frames']
        assert video_frames.ndim == 4

        if not self.keep_ratio:
            resized_frames = torch.stack(
                [F.resize(frame, size, antialias=True) for frame in video_frames]
            )
        else:
            _, _, src_h, src_w = video_frames.shape
            scale = min(target_w / max(src_w, 1), target_h / max(src_h, 1))
            new_w = max(1, int(src_w * scale))
            new_h = max(1, int(src_h * scale))
            fit_size = [new_h, new_w]
            resized_frames = torch.stack(
                [F.resize(frame, fit_size, antialias=True) for frame in video_frames]
            )
            # torchvision F.pad pads the wrong dimensions on the edge path for [T,C,H,W] uint8;
            # use nn.functional.pad with replicate so the output lands exactly on the target WH.
            pad_w = target_w - int(resized_frames.shape[-1])
            pad_h = target_h - int(resized_frames.shape[-2])
            pad_left = pad_w // 2
            pad_top = pad_h // 2
            pad_right = pad_w - pad_left
            pad_bottom = pad_h - pad_top
            pad_mode = "replicate" if self.padding_mode in ("edge", "replicate") else "constant"
            resized_frames = torch.nn.functional.pad(
                resized_frames.float(),
                (pad_left, pad_right, pad_top, pad_bottom),
                mode=pad_mode,
            )
            if video_frames.dtype == torch.uint8:
                resized_frames = resized_frames.round().clamp_(0, 255).to(torch.uint8)
            assert resized_frames.shape[-2:] == (target_h, target_w)

        results['video_frames'] = resized_frames

        t1 = time.time()
        results['resize_video_time'] = t1 - t0
        return results

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(keep_ratio={self.keep_ratio}, "
            f"padding_mode={self.padding_mode!r})"
        )


