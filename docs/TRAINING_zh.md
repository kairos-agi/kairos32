[English](TRAINING.md) | 简体中文

# 后训练

## 1. 所需文件

| | 位置 | 大小 |
|---|---|---|
| Kairos 预训练权重 | Kairos3.2-WAM-14B-Base（`model.safetensors`）（下载方式见 README） | 21.2 GB，FP32 |
| 文本编码器 | Qwen3.5-9B，本地目录（`hf download Qwen/Qwen3.5-9B`） | ~19 GB |
| 视频 VAE | `Wan-AI/Wan2.2-TI2V-5B` 中的 `Wan2.2_VAE.pth` | ~2.8 GB |
| 你的数据 | LeRobot v2.x 数据集（`docs/DATA.md`） | |
| CD-LAM（用于联合去噪） | `yufanwei/CD-LAM` 中的 `models/lam/model.pt`（`docs/LATENTS.md`） | 2.8 GB |

```bash
export KAIROS_PRETRAINED=/path/to/Kairos3.2-WAM-14B-Base/model.safetensors
export KAIROS_TEXT_ENCODER=/path/to/Qwen3.5-9B
export KAIROS_VAE=/path/to/Wan2.2_VAE.pth
export KAIROS_DATA=/path/to/my_lerobot_dataset
export KAIROS_STATS=/path/to/my_robot_stats.json
```

## 2. 配置

复制 `configs/posttrain/example_lerobot.py`，只修改其中的 `EDIT` 块：本体映射、预测时域（horizon）、GPU 数量和训练方案。该块以下的所有内容描述的是已发布权重的架构，必须保持原样。

已发布权重的模型开关会根据 checkpoint 元数据自动应用：

| 开关 | 已发布权重 | 对后训练的含义 |
|---|---|---|
| 一步视频（`simple_wam_cfg`） | 开启 | 一半的时间里，视频流被训练为一步式未来预测器 |
| 潜在动作联合去噪（`co_denoise_cfg`） | 开启 | 你的视频的 CD-LAM 潜在动作（latent action）会与动作一起联合去噪（co-denoising），需先提取（见 `docs/LATENTS.md`）；推荐使用。若想快速上手，设置 `CO_LATENT = None` 即可关闭，此时训练和推理只使用 UAS 动作（仅动作后训练；可以工作，但效果并非最优） |
| UAS 输入掩码（`uas_input_mask_cfg`） | 开启 | 未使用的 UAS 槽位在模型输入端被置零 |

请保持这些开关不变。`KAIROS_SIMPLE_WAM`、`KAIROS_CO_DENOISE`、`KAIROS_UAS_INPUT_MASK`（`0`/`1`）可在实验中覆盖它们；后训练得到的 checkpoint 会记录实际使用的设置，推理时也会照此执行。

## 3. 先准备潜在动作和统计量，再开始训练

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

配置中的 `NUM_GPUS` 从 `WORLD_SIZE` 读取（`accelerate launch` 会为每个进程设置该变量），每卡 batch 为 `GLOBAL_BATCH / NUM_GPUS`。

工作目录中的输出：

| 文件 | 生成时机 | 用途 |
|---|---|---|
| `step-N-ema.safetensors` | 每 `SAVE_STEPS` 步 | **评测和部署请使用这个文件**（FP32 EMA） |
| `step-N.safetensors` | 每 `SAVE_STEPS` 步 | 原始训练权重（BF16） |
| `step-N/` | 每 `SAVE_STEPS_OPT` 步 | 完整训练状态；每个约 120 GB。重新运行同一条命令会从最新的一个续训 |
| `tensorboard/` 风格的日志 | 持续写入 | loss、学习率、梯度范数 |

磁盘空间不足时请自行删除旧的 `step-N/` 文件夹；保留最新的一个以便续训。

## 4. 参考训练方案

示例配置中的默认值是少样本后训练（每个任务约 100 条演示）推荐的起点：

| | 默认值 |
|---|---|
| GPU | 16（2 节点 x 8 A800-80GB） |
| 全局 batch | 256（每卡 16） |
| 优化器 | AdamW，lr 5e-5，betas (0.9, 0.95)，无权重衰减，梯度裁剪 1.0 |
| 预热 | 250 个优化器步，从 1% 线性增长 |
| 步数 | 15,000；评测多个 EMA checkpoint（例如 6,000 和 15,000） |
| EMA | 衰减 0.999，每 5 步更新一次；FP32，切分到各 GPU 上并原地更新（8 卡时每卡约 2.6 GB）。在 `trainer_cfg` 中设置 `ema_impl='cpu'` 可改为放在 rank 0 的 CPU 上（更慢，不占用 GPU 显存） |
| 预测时域 | 30 Hz 下 32 个动作，视频 7.5 Hz，448 x 256 |
| 采样 | 每个数据集根目录（任务）被抽到的概率相同（`task_balance='root'`） |

演示数据较少时，较早的 checkpoint 有时反而更好；请保存并评测多个 checkpoint。显存：在 16 卡 ZeRO-1 下，每卡 batch 16 可以放进 80 GB GPU。GPU 更少时，每卡的优化器状态会变大；如果显存不足，请降低每卡 batch（和/或全局 batch）。最初几步较慢：flex-attention kernel 需要编译和自动调优（缓存在 `TORCHINDUCTOR_CACHE_DIR` 中）。

## 5. 训练哪些参数

所有 DiT 权重（视频流 4.05B + 动作流 1.24B 参数）都参与训练；文本编码器和 VAE 保持冻结。
