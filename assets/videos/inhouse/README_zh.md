[English](README.md) | 简体中文

# 内部数据视频对比

`episode_000000` 是来自内部数据的一个补充示例。配对预览左侧为 Kairos 3.2（4B Video DiT），右侧为 PF-Cosmos（16B）。

| 片段 | 分辨率 | 帧率 | 时长 |
|---|---|---|---|
| [Kairos](kairos/episode_000000.mp4) | 1280 × 720 | 16 fps | 5.0625 s |
| [PF-Cosmos](pf_cosmos/episode_000000.mp4) | 1280 × 720 | 24 fps | 5.041667 s |
| [对比 MP4](comparison/episode_000000.mp4) | 1280 × 360 | 48 fps | 5.0625 s |
| [对比 GIF](comparison/episode_000000.gif) | 800 × 226 | 10 fps | 约 5.1 s |

Kairos 使用 Lanczos 从 1248 × 720 水平重采样到 1280 × 720，未做裁剪或填充，并以 CRF 18 编码为 H.264 / YUV420p。PF-Cosmos 保留其原始 H.264 视频流，未重新编码。两个片段都使用 fast-start 元数据，并保留各自原始的帧率和时长。原始源文件保持不变；其 SHA-256 值以及源/输出尺寸记录在 `manifest.json` 中。

配对 MP4 保留两个片段的原始播放速度和完整时长。两个归一化后的 1280 × 720 片段均缩放到 640 × 360，并直接拼接，不加黑边填充。两者同时开始；PF-Cosmos 在最后一帧定格 1/48 s，直到 Kairos 结束。配对视频以 CRF 20 编码为 H.264 / YUV420p。循环播放的 GIF 使用了更少的帧和颜色；如需更清晰的画面，请查看 MP4。
