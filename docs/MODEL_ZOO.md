English | [简体中文](MODEL_ZOO_zh.md)

# Kairos 3.2 model zoo

| Model | What it is | Download |
|---|---|---|
| **Kairos3.2-WAM-14B-Base** | Base world-action model (video DiT 4.05B + action DiT 1.24B), for post-training | [Hugging Face](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Base) |
| **Kairos3.2-WAM-14B-Generalist** | Post-trained for LIBERO, LIBERO-Plus, RoboTwin 2.0 and RoboCasa50; benchmark reproduction in `examples/` | [Hugging Face](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Generalist) |

## Kairos3.2-WAM-14B-Base

| | |
|---|---|
| File | `model.safetensors` from [ACERobotics/Kairos3.2-WAM-14B-Base](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Base) (`hf download ACERobotics/Kairos3.2-WAM-14B-Base`) |
| Format | safetensors, FP32, 1,917 tensors, 21,173,415,344 bytes |
| SHA-256 | `d0abef93984e6e12216152c2ae8e817be85a30251d39d1d14be659fd5891f388` |
| Contents | DiT weights only (EMA of pre-training). The text encoder (Qwen3.5-9B) and the video VAE (Wan2.2) are downloaded from their authors (`docs/TRAINING.md`) |
| Model switches recorded in the file | one-step video prediction, latent-action co-denoising (actions read latents), UAS input mask; applied automatically by the training configs and the policy |
| Action space | UAS-256 (`docs/DATA.md`) |
| Use | post-train on your robot (`docs/TRAINING.md`, examples in `docs/EXAMPLES.md`), then run `kairos.inference.policy.KairosPolicy` |
