English | [简体中文](README_zh.md)

# PAI-Bench-G video comparisons

Two selected robot-subset examples: `robot_019` and `robot_096`.
Each compares Kairos 3.2 (4B Video DiT) with PF-Cosmos (16B).
Filenames identify the sample and model. The brief display instructions summarize
the visible actions; they are not the full generation prompts.

The individual MP4s preserve the supplied clips' full duration, resolution, frame count
and frame rate. All individual clips retain the original H.264 video streams without
re-encoding.
All MP4s use fast-start metadata for web playback. The source files are not modified.
Source SHA-256 values and per-file encoding information are recorded in `manifest.json`.

| Files | Resolution | Frame rate | Duration |
|---|---|---|---|
| `robot_*_kairos.mp4` | 1280 × 720 | 16 fps | 5.0625 s |
| `robot_*_pf_cosmos.mp4` | 1280 × 720 | 24 fps | 5.041667 s |
| `robot_*_comparison.mp4` | 1280 × 360 | 48 fps | 5.0625 s |
| `robot_*_comparison.gif` | 800 × 225 | 10 fps | approximately 5.1 s |

The paired clips show Kairos on the left and PF-Cosmos on the right. They start together
and retain the original playback speed. The shorter clip holds its last frame until the
longer clip ends: PF-Cosmos holds for 1/48 s in each pair.
The paired MP4s are encoded at CRF 20. No interval is cropped,
trimmed or sped up. GIF previews loop and use fewer frames and colors; MP4 links are
available for a clearer view.
