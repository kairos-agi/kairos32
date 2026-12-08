[English](README.md) | 简体中文

# Base 模型：LIBERO 上的开环动作误差

## 1. 目的与输入

用于检查 **Kairos3.2-WAM-14B-Base** 能否在你的机器上正确加载并给出正确预测，同时提供参考数值，便于对齐其他实现。Base 模型无需额外后训练，直接在 OmniUAS 中预测 LIBERO 的末端执行器动作。

`input/` 包含来自公开 LIBERO-10 数据集（`IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`，8 个任务各取第一个 episode（回合），帧 0 / 40 / 80 / 120）的 32 个窗口，其中动作已转换为 OmniUAS 格式的绝对末端执行器目标：

| 文件 | 内容 |
|---|---|
| `windows.npz` | `image`、`wrist_image`：第 t 帧的 `[32, 256, 256, 3]` uint8 RGB（agent 视角、腕部视角）；`eef_pose`：`[32, 7]`，机器人基座坐标系下的末端执行器位姿 `[x, y, z, qx, qy, qz, qw]`（单位 m）；`gripper_open`：`[32, 1]` 夹爪开合度，0 = 闭合，1 = 张开；`gt_eef_target`、`gt_gripper_open`：记录的第 t+1 .. t+36 步动作，形状分别为 `[32, 36, 7]` 和 `[32, 36, 1]` |
| `prompts.json` | 每个窗口的任务指令 |
| `windows.json` | 每个窗口的来源 episode 索引、帧号和任务 |
| `libero_uas_stats.json` | LIBERO 的 OmniUAS 归一化统计 |
| `meta/info.json` | 控制频率（20 Hz） |

`config.py` 是模型定义，包含 LIBERO 的相机 / 状态 / 动作映射、512 × 256 的输入画布，以及 36 步的动作块（每 3 个动作步对应一帧视频）。

## 2. 运行

在仓库 README 所述的模型环境中，下载并校验 Base 模型包：

```bash
python scripts/download_models.py --model base
source checkpoints/base.env
python examples/base_openloop_libero/run.py
```

需要一张 80 GB 显存的 GPU；在 A800 上加载约需 3 分钟，每个窗口约需 2 s。

## 3. 预期结果

程序会写出 `output/metrics.json` 和 `output/predictions.npz`（每个字段形状为 `[32, 36, n]`，单位同上），并打印误差。请将其与下方参考值比较，参考值是在 A800 上用同一命令测得的：

| 相对于记录动作的误差（平均绝对误差，32 个窗口 × 36 步） | 参考值 |
|---|---|
| 末端执行器位置 | 0.0417 m |
| 末端执行器四元数 | 0.0304 |
| 夹爪开合度 | 0.1000 |
| 两个字段上的 L1 | 0.0676 |

GPU 内核并非逐位确定，因此不同运行、不同 GPU 之间的数值会略有差异；配置正确时，结果与上表的偏差约在 2 % 以内。若要逐条预测完全一致，还需使用 `kairos.inference.policy` 的噪声采样（seed 0）。
