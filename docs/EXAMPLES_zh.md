[English](EXAMPLES.md) | 简体中文

# 本体示例

Kairos 用同一个 256 维的统一动作空间（UAS-256，`docs/DATA.md`）来表示所有机器人。你不需要改变数据的形状：后训练配置只需说明**你的 LeRobot 数据集中哪些列放进哪些 UAS 槽位**。没有填充的槽位会被屏蔽并忽略。

可直接修改使用的配置位于 `configs/posttrain/examples/`。每个都是完整的后训练配置（`configs/posttrain/example_lerobot.py`），只改动了 `EMBODIMENT` 块；复制最接近你机器人的那个，按你的 `meta/info.json` 修正列索引和相机名称，就完成了。

| 示例 | 机器人 | 填充的 UAS 槽位 |
|---|---|---|
| `single_arm_6dof_gripper.py` | 一条 6 自由度手臂 + 夹爪 | arm 0–5，gripper 32 |
| `single_arm_7dof_eef.py` | 一条 7 自由度手臂，末端执行器控制 | eef pose 14–22，gripper 32 |
| `dual_arm_6dof_gripper.py` | 两条 6 自由度手臂 + 夹爪（ALOHA 风格） | arm 0–5 和 7–12，grippers 32–33 |
| `dual_arm_7dof_gripper.py` | 两条 7 自由度手臂 + 夹爪、头部、腰部 | arm 0–13，grippers 32–33，waist 130–131，head 135–136 |
| `humanoid_unitree_g1.py` | 人形机器人：双臂、灵巧手（腿、腰、躯干） | arm 0–13，hands 34–39 / 58–63，（legs 150–161，waist 130–132，torso 144–146） |
| `libero.py` | LIBERO / LIBERO-Plus Franka Panda（OSC 控制），需先运行 `tools/convert_libero.py` | eef pose 14–22，gripper 32 |

`python tests/test_examples.py` 会检查所有示例：它按文档中的列布局构造合成录制数据，按训练时的方式编码、按推理时的方式解码，并验证往返结果一致。

## 如何阅读映射

```python
state={
    'arm_joint.left': ('observation.state', [0, 1, 2, 3, 4, 5]),   # field: (parquet column, indices in it)
    'gripper.left':   ('observation.state', [6]),
},
```

- **字段（field）** 指定一个 UAS 槽位及左右侧。**索引（indices）** 按顺序从一个 parquet 列中取值。
- `state` 描述时刻 t 的观测，`action` 描述时刻 t 下发的指令；两者要声明相同的字段。
- 值的个数少于槽位容量没有问题：6 自由度手臂填充手臂槽位 0–5，槽位 6 保持屏蔽；6 关节的手填充 24 个手部槽位中的 6 个。

## 关键约定

1. **单臂使用 `left` 字段。** 预训练中的单臂机器人就是这样存储的。
2. **字段内的关节顺序保持原样。** 模型会学习你机器人的关节顺序；在状态与动作之间、训练与部署之间都要保持一致。
3. **夹爪会被换算为开合度** 0（闭合）… 1（张开），换算依据是用你原始单位给出的 `gripper=dict(closed=…, open=…)`。状态和动作必须使用相同的约定。
4. **关节、手和腿是绝对目标。** 末端执行器位姿、腰部和头部是相对于动作块起点的状态来学习的；策略会把当前状态加回去，因此在所有情况下返回的都是绝对目标。
5. **末端执行器位姿** 需要 7 个数（`x, y, z` + 四元数；`quaternion_order='xyzw'` 或 `'wxyz'`），并表示在一个在动作块期间不会移动的坐标系中（例如固定的机器人基座）。使用 `arm_control_mode='eef'`；此时模型预测位姿而不是手臂关节。
6. **腰部和头部** 分别取 (yaw, pitch, roll) 和 (yaw, pitch) 的前缀。如果你的录制数据以其他顺序存储，请按 UAS 顺序列出索引（G1 示例中腰部按 yaw、roll、pitch 存储，用 `[26, 28, 27]` 来映射）。
7. **躯干（torso）** 最多容纳 6 个由数据集定义、按原样存储的通道（例如根部 roll、pitch、yaw 角速度）。必须用 `torso_contract=dict(state=…, action=…, units=…, frame=…)` 对它们加以说明。
8. **混合录制数据。** 如果一个数据集包含不同宽度的 episode（回合），例如带腿和不带腿的 G1，请给出 `EMBODIMENT = {width: mapping, ...}`；每个 episode 按第一个状态列的宽度进行匹配。所有变体共享相机和控制模式。
9. **相机** 会缩放到同一高度，并按列出的顺序从左到右拼接。优先选择部署时可用的视角；第一个相机应为主视角（头部或第三人称视角），它也是提取潜在动作（latent action）时使用的视角（`docs/LATENTS.md`）。

## LIBERO

`libero.py` 在四个 LIBERO 子集（spatial、object、goal、10）上同时对 Base 模型做后训练，并用 `tools/eval_libero.sh` 在 LIBERO 仿真器中进行闭环评测。按下面的步骤操作，可以复现 **97.6% 的平均成功率**（step 15000，原始权重；结果表见本节末尾）。

> **这是一次流程检查。** 该训练使用较小的全局 batch（64），并未完全收敛：在 step 15000 时 libero_10 和 EMA 权重仍在提升。请用它来验证数据转换、统计量、潜在动作、训练和推理是否都配置正确；平均成功率与 97.6 相差在约 1 个百分点以内，即说明配置正确。

### 数据

本示例使用 Hugging Face 上 IPEC-COMMUNITY 发布的 LIBERO LeRobot 数据集（`IPEC-COMMUNITY/libero_{spatial,object,goal,10}_no_noops_1.0.0_lerobot`）：LeRobot v2.1，每个 episode 的每个相机一个 mp4，按真实的 20 Hz 控制频率录制。其他 LIBERO 上传版本（`lerobot/libero`、`physical-intelligence/libero`、`HuggingFaceVLA/libero`）包含相同的 1693 个 episode，但声明为 10 fps，并且使用 LeRobot v3.0 或把图像存放在 parquet 文件中；这里的数据集读取器需要带视频的 v2.x，而模型基于物理时间的位置编码需要真实的帧率。

**为什么需要转换步骤。** LIBERO 存储的是每一步的 robosuite OSC_POSE *指令*：归一化到 [-1, 1] 的位置增量和旋转向量增量，外加一个夹爪指令。Kairos 学习的是绝对的末端执行器目标（相对于动作块起点表示）。`tools/convert_libero.py` 会按照 LIBERO 的控制器限幅（0.05 m、0.5 rad）重建每条指令所要求的目标：

```
p_target[j] = p[j-1] + 0.05 * clip(cmd_xyz[j-1], -1, 1)
R_target[j] = Exp(0.5 * clip(cmd_rotvec[j-1], -1, 1)) @ R[j-1]
```

并在原有列旁边写入四列：`observation.eef_pose` 和 `action.eef_target`（`x, y, z, qx, qy, qz, qw`）、`observation.gripper_open`（第一个手指关节 / 0.04 m）以及 `action.gripper_open`（以开合度表示的指令）。公开的 LeRobot 数据集使用的夹爪指令是 1 = 张开 / 0 = 闭合，LIBERO-Plus 和原始 robosuite 使用 -1 = 张开 / +1 = 闭合；该工具会根据数值自动判断是哪一种（可用 `--gripper-action` 强制指定）。

**损坏的视频。** 该工具还会把每个视频完整解码一遍。公开数据集中有一个文件无法解码（libero_goal 中 episode 82 的腕部视频，源文件即已损坏）；工具会排除该 episode，并记录在 `meta/kairos_excluded_episodes.json` 中。否则，训练会在首次采样到该 episode 时因 PyAV `InvalidDataError` 而中断。

**设置**（已写在 `libero.py` 中）：agent 视角相机与腕部相机左右并排（512 x 256），20 Hz 数据，动作块为 36 步（1.8 s），每 3 个动作步取一帧视频，末端执行器控制，单臂使用 left 槽位；四个根目录等概率采样（`task_balance='root'`）。一个 UAS 统计文件和一个潜在动作统计文件覆盖全部四个子集。

### 准备与训练

```bash
SUITES="libero_spatial libero_object libero_goal libero_10"
for s in $SUITES; do
  hf download IPEC-COMMUNITY/${s}_no_noops_1.0.0_lerobot --repo-type dataset --local-dir data/$s
  python tools/convert_libero.py --src data/$s --dst data/${s}_kairos
done
export KAIROS_DATA=data/libero_spatial_kairos,data/libero_object_kairos,data/libero_goal_kairos,data/libero_10_kairos
export KAIROS_STATS=data/libero_uas_stats.json KAIROS_LATENT_STATS=data/libero_latent_stats.json
python tools/compute_uas_stats.py --config configs/posttrain/examples/libero.py --output $KAIROS_STATS
for s in $SUITES; do      # one GPU each; add --num-shards / --shard-index to spread a suite over GPUs
  python tools/extract_latents.py --root data/${s}_kairos --camera observation.images.image \
      --cdlam-ckpt checkpoints/CD-LAM/models/lam/model.pt --out data/${s}_kairos/kairos_latents
done
python tools/compute_latent_stats.py --output $KAIROS_LATENT_STATS \
    --latents data/libero_spatial_kairos/kairos_latents data/libero_object_kairos/kairos_latents \
              data/libero_goal_kairos/kairos_latents data/libero_10_kairos/kairos_latents

# reference run: 4 nodes x 8 GPUs (A800 80 GB), global batch 64 = 2 per GPU; run on every node
accelerate launch --config_file configs/accelerate/zero1.yaml --num_processes 32 --num_machines 4 \
    --machine_rank $NODE_RANK --main_process_ip $MASTER_ADDR --main_process_port 29500 \
    tools/train.py --config configs/posttrain/examples/libero.py --work_dir work/libero
```

在 32 张 A800 GPU 上训练每步约 2.6 s（15000 步约 11 小时）。每 1000 步写出一次 `step-N.safetensors` 和 `step-N-ema.safetensors`，每 3000 步写出一次完整的续训状态（总计约 750 GB）。使用不同数量的 GPU 时请保持 `GLOBAL_BATCH = 64`；它必须能被 GPU 数整除。学习率在 250 步预热之后保持恒定，因此训练中断后从保存的状态续训，学习率调度完全相同。

### 在仿真器中评测

模型返回的是绝对目标（`action.eef_target`、`action.gripper_open`）。为了驱动 robosuite 的 OSC_POSE 控制器，`tools/eval_libero.py` 会根据*当前*状态把每个目标转换回指令：`clip((p_target - p) / 0.05, -1, 1)`、`clip(rotvec(R_target @ R^T) / 0.5, -1, 1)`，夹爪为 `1 - 2 * openness`（robosuite：-1 张开，+1 闭合）。

客户端需要一个单独的 LIBERO 仿真器环境：[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 包，搭配 robosuite 1.4.0、MuJoCo 2.3.7、bddl 1.0.1 和 PyTorch（参考环境：Python 3.10、numpy 1.26.4、torch 2.6.0），在 GPU 上用 EGL 渲染。可以直接使用 `scripts/setup_env.sh` 创建的 LIBERO 环境：`LIBERO_PYTHON=tools/closed_loop_benchmarks/env/prefixes/libero/bin/python` 和 `LIBERO_CONFIG_PATH=tools/closed_loop_benchmarks/env/config/libero`。模型服务运行在模型环境中，`KAIROS_*` 变量与训练时相同（`KAIROS_DATA` 必须指向转换后的根目录：服务端从中读取 20 Hz 的动作时钟）。

```bash
LIBERO_PYTHON=/path/to/libero-env/bin/python \
  bash tools/eval_libero.sh work/libero/step-15000.safetensors eval/step-15000
python tools/eval_libero.py summarize eval/step-15000      # again at any time; also written to summary.json
```

评测协议：使用官方固定的初始状态，每个子集 10 个任务 x 50 个 episode（共 2000 个 episode）；reset 之后执行 10 个空操作步；两个相机都旋转 180 度，与 LeRobot 数据集一致；每个动作块的 36 个动作中执行 16 个后再调用下一次策略；步数上限为 220 / 280 / 300 / 520（spatial / object / goal / 10）。在一个配备 8 张 80 GB GPU 的节点上（每张 GPU 运行一个模型服务和两个客户端），每个子集约需 25-30 分钟。

### 参考结果

上述训练在 step 15000 时各子集的成功率（%），每个子集 500 个 episode。Raw = `step-15000.safetensors`，EMA = `step-15000-ema.safetensors`。

| step | 权重 | spatial | object | goal | 10 | 平均 |
|---|---|---|---|---|---|---|
| 15000 | raw | 99.8 | 98.6 | 97.0 | 95.0 | **97.60** |
| 15000 | EMA | 98.8 | 100.0 | 96.2 | 93.6 | 97.15 |

如何解读：
* **97.6% 的平均成功率（原始权重）** 是用来对比的数字；EMA 权重紧随其后（97.15）。
* 该训练并未完全收敛；训练更久或使用更大的 batch 很可能会更高，尤其是在 libero_10 上。
* 由于 GPU 推理不是逐位精确的，同一个 checkpoint 的多次评测在每个子集上可能相差几个 episode。
* 策略调用失败的 episode 记为错误（error）而不是失败，不计入成功率；汇总结果会按子集列出错误数。重新运行同一条 `tools/eval_libero.sh` 命令，只会重新评测这些 episode。

`python tests/test_libero_convert.py` 会在合成 episode 上将转换结果与参考目标进行比对检查。

## 新机器人检查清单

1. 打开 `meta/info.json`，记下列名、宽度和 fps。
2. 编写映射（从最接近的示例开始），并在一个样本上检查：
   ```python
   from mmengine.config import Config
   from kairos.datasets import build_dataset
   ds = build_dataset(Config.fromfile('configs/posttrain/my_robot.py').data.train)
   s = ds[0]
   print(s['robot_action_mask'][0].nonzero().flatten())   # the UAS dims you supervise
   ```
3. 计算归一化统计（`tools/compute_uas_stats.py`）和潜在动作（`tools/extract_latents.py`、`tools/compute_latent_stats.py`）。
4. 训练，然后在留出的 episode 上运行 `tools/eval_openloop.py`；以你自己的单位给出的逐字段误差，能很快暴露错误的索引或夹爪约定。
