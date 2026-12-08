English | [简体中文](TRAINING_zh.md)

# Post-training

## 1. Files you need

| | Where | Size |
|---|---|---|
| Kairos pre-trained weights | Kairos3.2-WAM-14B-Base (`model.safetensors`) (see the README for the download) | 21.2 GB, FP32 |
| Text encoder | Qwen3.5-9B, local directory (`hf download Qwen/Qwen3.5-9B`) | ~19 GB |
| Video VAE | `Wan2.2_VAE.pth` from `Wan-AI/Wan2.2-TI2V-5B` | ~2.8 GB |
| Your data | LeRobot v2.x dataset (`docs/DATA.md`) | |
| CD-LAM (for co-denoising) | `models/lam/model.pt` of `yufanwei/CD-LAM` (`docs/LATENTS.md`) | 2.8 GB |

```bash
export KAIROS_PRETRAINED=/path/to/Kairos3.2-WAM-14B-Base/model.safetensors
export KAIROS_TEXT_ENCODER=/path/to/Qwen3.5-9B
export KAIROS_VAE=/path/to/Wan2.2_VAE.pth
export KAIROS_DATA=/path/to/my_lerobot_dataset
export KAIROS_STATS=/path/to/my_robot_stats.json
```

## 2. Config

Copy `configs/posttrain/example_lerobot.py` and edit only its `EDIT` block: the embodiment mapping, the
horizon, the number of GPUs and the recipe. Everything below that block describes the architecture of
the released weights and must stay as it is.

The model switches of the released weights are applied automatically from the checkpoint metadata:

| Switch | Released weights | What it means for post-training |
|---|---|---|
| one-step video (`simple_wam_cfg`) | on | the video stream is trained as a one-step future predictor half of the time |
| latent-action co-denoising (`co_denoise_cfg`) | on | the CD-LAM latent actions of your videos are denoised together with the actions (extract them first, `docs/LATENTS.md`); recommended. For a quick start, `CO_LATENT = None` switches it off and training and inference use only the UAS actions (action-only post-training; works, but results are not optimal) |
| UAS input mask (`uas_input_mask_cfg`) | on | unused UAS slots are zeroed on the model input |

Keep them as they are. `KAIROS_SIMPLE_WAM`, `KAIROS_CO_DENOISE`, `KAIROS_UAS_INPUT_MASK` (`0`/`1`)
override them for experiments; the post-trained checkpoint records whatever was used, and inference follows it.

## 3. Latents and statistics, then training

```bash
# latent actions for co-denoising (recommended, docs/LATENTS.md); skipped only in the quick action-only mode (CO_LATENT = None)
python tools/extract_latents.py --root $KAIROS_DATA --camera observation.images.top \
    --cdlam-ckpt checkpoints/CD-LAM/models/lam/model.pt --out $KAIROS_DATA/kairos_latents
python tools/compute_latent_stats.py --latents $KAIROS_DATA/kairos_latents \
    --output $KAIROS_DATA/kairos_latents/latent_action_qstats.json
export KAIROS_LATENT_STATS=$KAIROS_DATA/kairos_latents/latent_action_qstats.json

# action normalization statistics
python tools/compute_uas_stats.py --config configs/posttrain/my_robot.py --output $KAIROS_STATS

# on every node (example: 2 nodes x 8 GPUs, node rank in $NODE_RANK)
accelerate launch --config_file configs/accelerate/zero1.yaml \
    --num_processes 16 --num_machines 2 --machine_rank $NODE_RANK \
    --main_process_ip $MASTER_ADDR --main_process_port 29500 \
    tools/train.py --config configs/posttrain/my_robot.py --work_dir work/my_robot
```

`NUM_GPUS` in the config is read from `WORLD_SIZE`, which `accelerate launch` sets for every process,
and the per-GPU batch is `GLOBAL_BATCH / NUM_GPUS`.

Outputs in the work dir:

| File | When | Use |
|---|---|---|
| `step-N-ema.safetensors` | every `SAVE_STEPS` | **evaluate and deploy this one** (FP32 EMA) |
| `step-N.safetensors` | every `SAVE_STEPS` | raw training weights (BF16) |
| `step-N/` | every `SAVE_STEPS_OPT` | full training state; ~120 GB each. Re-running the same command resumes from the newest one |
| `tensorboard/`-style logs | continuously | loss, learning rate, gradient norm |

Delete old `step-N/` folders yourself if disk is short; keep the newest one to be able to resume.

## 4. Reference recipe

The defaults in the example config are a recommended starting point for few-shot post-training
(on the order of 100 demonstrations per task):

| | Default |
|---|---|
| GPUs | 16 (2 nodes x 8 A800-80GB) |
| Global batch | 256 (16 per GPU) |
| Optimizer | AdamW, lr 5e-5, betas (0.9, 0.95), no weight decay, gradient clipping 1.0 |
| Warm-up | 250 optimizer steps, linear from 1% |
| Steps | 15,000; evaluate several EMA checkpoints (e.g. 6,000 and 15,000) |
| EMA | decay 0.999, updated every 5 steps; FP32, sharded over the GPUs and updated in place (about 2.6 GB per GPU with 8 GPUs). Set `ema_impl='cpu'` in `trainer_cfg` to keep it on rank 0's CPU instead (slower, no GPU memory) |
| Horizon | 32 actions at 30 Hz, video at 7.5 Hz, 448 x 256 |
| Sampling | every dataset root (task) equally likely (`task_balance='root'`) |

With few demonstrations the earlier checkpoint is sometimes the better one; save and evaluate several.
Memory: the per-GPU batch of 16 fits an 80 GB GPU with ZeRO-1 on 16 GPUs. On fewer GPUs the optimizer
state per GPU grows; lower the per-GPU batch (and/or the global batch) if you run out of memory.
The first steps are slow: flex-attention kernels are compiled and autotuned (cached in
`TORCHINDUCTOR_CACHE_DIR`).

## 5. What is trained

All DiT weights (video stream 4.05B + action stream 1.24B parameters) are trained; the text encoder and
the VAE stay frozen.
