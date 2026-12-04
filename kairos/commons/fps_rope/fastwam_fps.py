"""Sample fps metadata (action / video / VAE input clocks) used by the FPS-aware RoPE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FastWamFpsRates:
    action_input_fps: float
    video_fps: float
    vae_input_fps: float

    def as_sample_dict(self) -> dict[str, float]:
        return {
            "action_input_fps": self.action_input_fps,
            "video_fps": self.video_fps,
            "vae_input_fps": self.vae_input_fps,
        }


def derive_fastwam_fps_rates(
    *,
    meta_fps: float,
    global_sample_stride: int = 1,
    action_video_freq_ratio: int = 1,
) -> FastWamFpsRates:
    """Derive per-sample FPS keys consumed by FPS-RoPE training."""
    meta_fps_f = float(meta_fps)
    stride = int(global_sample_stride)
    ratio = int(action_video_freq_ratio)
    if meta_fps_f <= 0:
        raise ValueError(f"meta_fps must be positive, got {meta_fps_f}")
    if stride <= 0:
        raise ValueError(f"global_sample_stride must be positive, got {stride}")
    if ratio <= 0:
        raise ValueError(f"action_video_freq_ratio must be positive, got {ratio}")

    action_fps = meta_fps_f / float(stride)
    video_fps = action_fps / float(ratio)
    return FastWamFpsRates(
        action_input_fps=action_fps,
        video_fps=video_fps,
        vae_input_fps=video_fps,
    )


def _read_lerobot_meta_fps(robot_video_dataset: Any) -> float:
    base = robot_video_dataset
    if hasattr(base, "lerobot_dataset"):
        inner = base.lerobot_dataset
        if hasattr(inner, "multi_dataset") and hasattr(inner.multi_dataset, "fps"):
            return float(inner.multi_dataset.fps)
        if hasattr(inner, "fps"):
            return float(inner.fps)
    if hasattr(base, "fps"):
        return float(base.fps)
    raise ValueError("cannot resolve LeRobot meta fps from FastWAM RobotVideoDataset")


def resolve_fastwam_fps_from_robot_dataset(robot_video_dataset: Any) -> FastWamFpsRates:
    """Resolve FPS rates from an instantiated FastWAM RobotVideoDataset."""
    meta_fps = _read_lerobot_meta_fps(robot_video_dataset)
    stride = int(getattr(robot_video_dataset, "global_sample_stride", 1))
    ratio = int(getattr(robot_video_dataset, "action_video_freq_ratio", 1))
    return derive_fastwam_fps_rates(
        meta_fps=meta_fps,
        global_sample_stride=stride,
        action_video_freq_ratio=ratio,
    )


def _positive_float(value: Any, name: str) -> float:
    out = float(value)
    if out <= 0:
        raise ValueError(f"{name} must be positive, got {out}")
    return out


def derive_infer_fps_rates_from_constants(
    *,
    meta_fps: float,
    global_sample_stride: int,
    action_video_freq_ratio: int,
) -> FastWamFpsRates:
    return derive_fastwam_fps_rates(
        meta_fps=meta_fps,
        global_sample_stride=global_sample_stride,
        action_video_freq_ratio=action_video_freq_ratio,
    )


def resolve_infer_fps_rope_kwargs(
    infer_cfg: dict[str, Any],
    pipeline_args: dict[str, Any] | None = None,
) -> dict[str, float | str]:
    """Build pipeline FPS-RoPE kwargs for inference/openloop."""
    pipeline_args = dict(pipeline_args or {})
    fps_rope_cfg = dict(pipeline_args.get("fps_rope_cfg") or {})
    require = bool(infer_cfg.get("require_fps_rope", False))
    rope_enabled = bool(fps_rope_cfg.get("enabled", False)) or bool(
        fps_rope_cfg.get("action_enabled", False)
    )
    if not require and not rope_enabled:
        return {}

    if "action_fps" in infer_cfg and "video_fps" in infer_cfg:
        video_fps = _positive_float(infer_cfg["video_fps"], "infer_cfg.video_fps")
        action_fps = _positive_float(infer_cfg["action_fps"], "infer_cfg.action_fps")
    elif all(
        key in infer_cfg
        for key in (
            "fastwam_meta_fps",
            "fastwam_global_sample_stride",
            "fastwam_action_video_freq_ratio",
        )
    ):
        derived = derive_infer_fps_rates_from_constants(
            meta_fps=float(infer_cfg["fastwam_meta_fps"]),
            global_sample_stride=int(infer_cfg["fastwam_global_sample_stride"]),
            action_video_freq_ratio=int(infer_cfg["fastwam_action_video_freq_ratio"]),
        )
        video_fps = derived.video_fps
        action_fps = derived.action_input_fps
    else:
        raise KeyError(
            "FPS-RoPE inference requires infer_cfg.action_fps/video_fps or "
            "fastwam_meta_fps/global_sample_stride/action_video_freq_ratio"
        )

    video_base = float(
        infer_cfg.get(
            "fps_rope_base_fps",
            fps_rope_cfg.get("base_fps", 16.0),
        )
    )
    action_rope_mode = str(
        infer_cfg.get(
            "action_rope_mode",
            fps_rope_cfg.get("action_rope_mode", "physical"),
        )
    )
    if action_rope_mode not in ("physical", "legacy"):
        raise ValueError(f"unsupported action_rope_mode={action_rope_mode!r}")

    offset = float(
        infer_cfg.get(
            "action_start_frame_offset",
            fps_rope_cfg.get("action_start_frame_offset", 1.0),
        )
    )
    if action_rope_mode == "physical" and not fps_rope_cfg.get("enabled", True):
        raise ValueError("physical action RoPE requires video FPS-RoPE enabled")

    return {
        "fps": video_fps,
        "action_fps": action_fps,
        "fps_rope_base_fps": video_base,
        "action_rope_mode": action_rope_mode,
        "action_start_frame_offset": offset,
    }
