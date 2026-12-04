# Third-party code

This repository includes code from the following projects. Their licenses apply to those parts.

| Code in this repository | Origin | License |
|---|---|---|
| `kairos/pipelines/diffsynth/_impl/` (pipeline base classes, Wan video DiT / VAE / text-encoder wrappers, schedulers, model manager, prompters, LoRA and VRAM utilities), modified | DiffSynth-Studio (ModelScope), https://github.com/modelscope/DiffSynth-Studio | Apache License 2.0 |
| Wan video VAE and DiT building blocks inside the files above | Wan (Wan-AI / Alibaba), https://github.com/Wan-Video | Apache License 2.0 |
| `kairos/pipelines/diffsynth/_impl/fla_local/`, modified (tensor-parallel variants added) | flash-linear-attention, https://github.com/fla-org/flash-linear-attention | MIT, see `kairos/pipelines/diffsynth/_impl/fla_local/LICENSE` |
| `kairos/pipelines/diffsynth/_impl/apex_modified/fused_layer_norm.py`, modified | NVIDIA Apex, https://github.com/NVIDIA/apex | BSD 3-Clause, see https://github.com/NVIDIA/apex/blob/master/LICENSE |
| `kairos/latent/lam_model/` (latent action model), modified (SDPA attention, device handling, rotary cache) | NVIDIA DreamDojo `external/lam/modules`, https://github.com/NVIDIA/DreamDojo at `02f119b7` | Apache License 2.0 |
| `kairos/latent/cdlam_video_preprocess.py` (official CD-LAM resize) | CD-LAM, https://github.com/yufanwei/CD-LAM at `aa1e2c33` | Apache License 2.0 |

Model files that are **not** included and must be downloaded from their authors:

| | Source | License |
|---|---|---|
| Qwen3.5-9B (text encoder) | https://huggingface.co/Qwen/Qwen3.5-9B | see the model page |
| Wan2.2 VAE (`Wan2.2_VAE.pth`) | https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B | see the model page |
| CD-LAM Stage-1 (`models/lam/model.pt`, latent extraction) | https://huggingface.co/yufanwei/CD-LAM at `2a02c07f` | see the model page and the CD-LAM NOTICE |
