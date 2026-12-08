[English](MODEL_ZOO.md) | 简体中文

# Kairos 3.2 模型库

| 模型 | 说明 | 下载 |
|---|---|---|
| **Kairos3.2-WAM-14B-Base** | 基础世界-动作模型（WAM），包含视频 DiT 4.05B + 动作 DiT 1.24B，用于后训练 | [Hugging Face](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Base) |
| **Kairos3.2-WAM-14B-Generalist** | 针对 LIBERO、LIBERO-Plus、RoboTwin 2.0 和 RoboCasa50 做过后训练；基准复现见 `examples/` | [Hugging Face](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Generalist) |

## Kairos3.2-WAM-14B-Base

| | |
|---|---|
| 文件 | [ACERobotics/Kairos3.2-WAM-14B-Base](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Base) 中的 `model.safetensors`（`hf download ACERobotics/Kairos3.2-WAM-14B-Base`） |
| 格式 | safetensors，FP32，1,917 个张量，21,173,415,344 字节 |
| SHA-256 | `d0abef93984e6e12216152c2ae8e817be85a30251d39d1d14be659fd5891f388` |
| 内容 | 仅含 DiT 权重（预训练的 EMA）。文本编码器（Qwen3.5-9B）和视频 VAE（Wan2.2）需从其作者处下载（`docs/TRAINING.md`） |
| 文件中记录的模型开关 | 一步视频预测；潜在动作（latent action）联合去噪（co-denoising），其中动作读取潜在动作；UAS 输入掩码。均由训练配置和策略自动应用 |
| 动作空间 | UAS-256（`docs/DATA.md`） |
| 用法 | 在你的机器人上进行后训练（`docs/TRAINING.md`，示例见 `docs/EXAMPLES.md`），然后运行 `kairos.inference.policy.KairosPolicy` |
