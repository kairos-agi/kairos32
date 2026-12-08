English | [简体中文](README_zh.md)

# In-house video comparison

`episode_000000` is an additional example from in-house data.
The paired preview shows Kairos 3.2 (4B Video DiT) on the left
and PF-Cosmos (16B) on the right.

| Clip | Resolution | Frame rate | Duration |
|---|---|---|---|
| [Kairos](kairos/episode_000000.mp4) | 1280 × 720 | 16 fps | 5.0625 s |
| [PF-Cosmos](pf_cosmos/episode_000000.mp4) | 1280 × 720 | 24 fps | 5.041667 s |
| [Comparison MP4](comparison/episode_000000.mp4) | 1280 × 360 | 48 fps | 5.0625 s |
| [Comparison GIF](comparison/episode_000000.gif) | 800 × 226 | 10 fps | approximately 5.1 s |

Kairos is horizontally resampled from 1248 × 720 to 1280 × 720 with Lanczos,
without cropping or padding, and encoded as H.264 / YUV420p at CRF 18.
PF-Cosmos retains its original H.264 video stream without re-encoding.
Both clips use fast-start metadata and retain their original frame rates and durations.
The original source files remain unchanged; their SHA-256 values and source/output
dimensions are recorded in `manifest.json`.

The paired MP4 retains the original playback speed and full duration of both clips.
Both normalized 1280 × 720 clips are scaled to 640 × 360 and concatenated without
black padding. Both start together;
PF-Cosmos holds its last frame for 1/48 s until Kairos ends. The pair is encoded as
H.264 / YUV420p at CRF 20. The looping GIF uses fewer frames and colors; use the MP4
for a clearer view.
