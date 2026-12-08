[English](README.md) | 简体中文

# 视频生成对比卡片

主 README 在真机演示墙旁边展示这些循环播放的 WebP 卡片。画廊是一个可横向滚动的表格，配对预览固定宽 672 像素（每个模型 336 像素）。表格共三列：Instruction Following（指令遵循）、Physical Consistency（物理一致性）和 Geometry & Appearance Consistency（几何与外观一致性）。目前三个示例都在第一列；另外两列显示 TODO 占位图，留给未来的演示。列标题中的不换行填充，可以在 Markdown 渲染器移除内联 CSS 时防止预览被压缩；表格本身可原生滚动。每张卡片左侧为 Kairos 3.2（4B Video DiT），右侧为 PF-Cosmos（16B）。指令和模型名称显示在沿上边缘的半透明条带上。下方右对齐的说明文字描述了该示例中 PF-Cosmos 的失败表现。

| 卡片 | 指令 | 配对 MP4 |
|---|---|---|
| `robot_019.webp` | Put the pot in the sink.（把锅放进水槽。） | [robot_019](../paibench/robot_019_comparison.mp4) |
| `robot_096.webp` | Turn right with the tray.（端着托盘向右转。） | [robot_096](../paibench/robot_096_comparison.mp4) |
| `episode_000000.webp` | Close the microwave door.（关上微波炉门。） | [episode_000000](../inhouse/comparison/episode_000000.mp4) |

卡片保留 1280 × 360 的配对视频尺寸，带圆角，没有额外的页眉/页脚条带，也未做缩放。文字位于视频上下边缘的半透明背景上。标题和说明文字直接编码进图像，因此其布局不依赖 README 对 CSS 的支持。

WebP 预览以 16 fps 对原始播放时钟进行采样，约每 5.063 秒循环一次。在主 README 中点击卡片，即可打开原始的 48 fps 配对 MP4。源 MP4 文件保持不变。源文件哈希、标签和编码设置记录在 `manifest.json` 中。
