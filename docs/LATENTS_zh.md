[English](LATENTS.md) | 简体中文

# 用于联合去噪的潜在动作

发布的 Kairos 模型在预训练时启用了两个开关，后训练时应保持开启：

| 开关 | 作用 | 你需要准备什么 |
|---|---|---|
| **一步视频** | 一半的时间里，未来视频从纯噪声中一步预测得到，因此推理时不需要迭代式的视频去噪 | 无需准备；自动应用 |
| **潜在动作联合去噪** | 除机器人动作（UAS-256）之外，模型还会对*潜在动作*（latent action）去噪：这是由 CD-LAM 潜在动作模型计算出的、描述相邻帧之间视觉变化的 32 维编码。两者在相同噪声水平下联合去噪（co-denoising）；动作会通过注意力读取潜在动作 | 你的视频的潜在动作，提取方式须与预训练完全一致 |

**我们推荐提取潜在动作并使用联合去噪进行后训练**，这样效果最好。若想快速上手，**仅动作后训练**（`CO_LATENT = None`，无需提取）会关闭联合去噪：训练和推理都只使用 UAS 动作（后训练得到的 checkpoint 会记录这一点，策略也会照此执行）。这种方式可以工作，但效果并非最优。

## 1. 获取 CD-LAM

CD-LAM 已公开（Apache-2.0）：代码 https://github.com/yufanwei/CD-LAM ，权重 https://huggingface.co/yufanwei/CD-LAM 。请务必使用下面这个文件；其他 checkpoint 得到的潜在动作会不同。

```bash
hf download yufanwei/CD-LAM models/lam/model.pt \
    --revision 2a02c07f4f5d1b731e0cf4e4fa1b9767ed592c1f --local-dir checkpoints/CD-LAM
# models/lam/model.pt: 2,839,525,895 bytes, sha256 084f9b1ad1e09926c217a0fe7668e672f2e93b89314a4ff18eeed20b6b5cb6ee
```

运行它所需的模型代码（来自 NVIDIA DreamDojo 的潜在动作编码器）以及官方的 CD-LAM 预处理都已包含在 `kairos/latent/` 中，你无需安装 CD-LAM 本身。

## 2. 为你的数据集提取潜在动作

```bash
python tools/extract_latents.py --root $KAIROS_DATA --camera observation.images.top \
    --cdlam-ckpt checkpoints/CD-LAM/models/lam/model.pt --out $KAIROS_DATA/kairos_latents
```

- `--camera`：主相机（头部 / 第三人称视角），**不要**用腕部相机。预训练是在主视角上计算潜在动作的。仅支持横屏视频（CD-LAM 会中心裁剪为 4:3）。
- 每个 episode（回合）一个文件：`kairos_latents/episode_XXXXXX.npy`，对于 `K` 帧的视频为 float32 `[K, 32]`，另有一个 `manifest.json`。第 `i` 行是第 `i` 帧的潜在动作：
  - 不超过 40 fps 时：第 `i` 行编码帧对（`i-1`, `i`）；第 0 行编码（0, 0），永远不会被使用；
  - 高于 40 fps 时：第 `2m-1` 行和第 `2m` 行编码（`2m-2`, `2m`）；训练只使用偶数行。
- 速度：单块 A800 上每个 300 帧的 episode 约 5 s（FP32，确定性计算）。每块 GPU 运行一个进程，使用 `--num-shards 8 --shard-index $i`。中断后可续跑：已完成的 episode 会被跳过。
- 如果数据集目录是只读的，可以把潜在动作写到其他位置，并在配置中指向它们（`latent_dirs=[...]`，每个数据集根目录对应一个文件夹）。

## 3. 归一化统计

```bash
python tools/compute_latent_stats.py --latents $KAIROS_DATA/kairos_latents \
    --output $KAIROS_DATA/kairos_latents/latent_action_qstats.json
```

在最多 5000 个 episode（种子 42）上按维度计算 1% / 99% 分位数，每个 episode 最多取 1000 个 token，不含第 0 行；与预训练时各数据集统计量的计算方法相同。潜在动作会依据这两个边界缩放到 [-1, 1] 并截断。

## 4. 在后训练中使用

在你的配置中（`configs/posttrain/example_lerobot.py` 中已经配好）：

```python
CO_LATENT = dict(
    subdir='kairos_latents',                       # or latent_dirs=['/path/a', ...], one per root
    stats_path='.../kairos_latents/latent_action_qstats.json',   # or one per root, or per root
                                                    # dict(default=path, episodes={index: path})
)
```

对于观测第 `t` 帧、预测第 `t+1 … t+H` 帧动作的窗口，同样第 `t+1 … t+H` 帧的潜在动作就是联合去噪的目标（每个动作步对应一个潜在动作 token，基于原生帧时钟）。没有潜在动作文件的 episode 会在不带潜在动作的情况下训练。设置 `CO_LATENT = None` 即为快速的仅动作后训练（关闭联合去噪；效果并非最优）。

推理不需要潜在动作：策略会从噪声出发，将潜在动作 token 与动作一起去噪，最终只返回动作。以仅动作方式后训练得到的 checkpoint 只预测动作。

## 5. 检查

```python
from mmengine.config import Config
from kairos.datasets import build_dataset
ds = build_dataset(Config.fromfile('configs/posttrain/my_robot.py').data.train)
print(sum(bool(ds[i]['co_latent_valid']) for i in range(0, len(ds), 100)) / len(range(0, len(ds), 100)))
```

这个比例应接近 1。训练期间，只要某个 batch 带有潜在动作，loss 的日志行中就会包含 `loss_co_latent`。
