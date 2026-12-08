[English](DATA.md) | 简体中文

# 准备数据

Kairos 的后训练数据是以 **LeRobot v2.0 / v2.1** 数据集形式存放在本地磁盘上的机器人演示：每个 episode（回合）对应一个 parquet 文件和每个相机一个 mp4，另有 `meta/info.json`、`meta/episodes.jsonl` 以及（可选的）`meta/tasks.jsonl`。LeRobot v3 数据集（一个文件包含多个 episode）需要先转换为 v2.1。

加载器的要求：

| | 要求 |
|---|---|
| 帧率 | parquet 行与视频使用同一个 `fps`（`meta/info.json`）。同一次训练的所有根目录必须一致。 |
| 状态 / 动作 | parquet 中的数值列，例如 `observation.state` 和 `action`。状态的第 `t` 行是第 `t` 帧的观测；动作的第 `t` 行是在第 `t` 帧下发的指令。 |
| 视频 | `videos/chunk-XXX/<camera key>/episode_XXXXXX.mp4`，长度不短于 parquet。能用 decord 解码时用 decord，否则用 PyAV（例如 AV1）。 |
| 指令 | `meta/episodes.jsonl` 中每个 episode 的 `tasks`（文本，或指向 `meta/tasks.jsonl` 的索引）。向数据集传入 `prompt=...` 可改用一条固定指令。 |

## 1. 统一动作空间（UAS-256）

模型在每个时间步读取并预测一个 256 维向量，所有机器人都相同。每个机器人只填充它具备的槽位；其余槽位不参与 loss 计算，并且（对于发布的 checkpoint）在模型输入端置零。槽位布局（索引从 0 开始）：

| 槽位 | 索引 | 内容 | 动作形式 |
|---|---|---|---|
| `arm_joint` | 0–13 | 左臂关节 0–6，右臂关节 7–13（rad） | 绝对目标 |
| `eef_pose` | 14–31 | 每条手臂：xyz + 旋转（6D，即旋转矩阵的前两列） | 相对动作块起点的增量 |
| `gripper` | 32–33 | 左 / 右开合度，0 = 闭合，1 = 张开 | 绝对值 |
| `dex_hand_joint` | 34–81 | 左手 34–57，右手 58–81，每只手最多 24 个关节，左对齐 | 绝对值 |
| `ego_hand_geometry` | 82–129 | 人手几何（仅用于预训练） | – |
| `waist` | 130–134 | yaw、pitch、roll（+2 个辅助维度） | 相对动作块起点的增量 |
| `head` | 135–136 | yaw、pitch | 相对动作块起点的增量 |
| `chassis` | 137–143 | 底盘位姿（本加载器不开放） | – |
| `torso` | 144–149 | 由数据集定义（例如根部 roll、pitch、yaw 角速度） | 按原样 |
| `leg_joint` | 150–161 | 左腿 150–155，右腿 156–161 | 绝对值 |
| `smpl_*` | 162–237 | 人体（仅用于预训练） | – |
| 保留 | 238–255 | – | – |

“相对动作块起点的增量”是指：对于在时刻 `t` 预测的动作块，每个目标 `t+1 … t+H` 都相对于 `t` 时刻观测到的状态来表示（位置取差值；旋转取 `R_target · R_tᵀ`）。策略会替你把它转换回绝对值（`docs/INFERENCE.md`）。

## 2. 映射你的数据列：`embodiment` 字典

在你复制的 `configs/posttrain/example_lerobot.py` 中：

```python
EMBODIMENT = dict(
    name='my_robot',
    cameras=['observation.images.top', 'observation.images.wrist'],  # concatenated left to right
    arm_control_mode='joint',            # 'joint' or 'eef'
    state={
        'arm_joint.left':  ('observation.state', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left':    ('observation.state', [7]),
    },
    action={
        'arm_joint.left':  ('action', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left':    ('action', [7]),
    },
    gripper=dict(closed=0.0, open=0.08),  # raw values; mapped linearly to openness 0..1 and clipped
    quaternion_order='xyzw',              # for eef_pose fields
)
```

每个条目的形式为 `field: (parquet column, list of indices in that column)`，即“字段: (parquet 列, 该列中的索引列表)”。支持的字段：

| 字段 | 索引数 | 说明 |
|---|---|---|
| `arm_joint.left` / `arm_joint.right` | 1–7 | 关节位置，单位 rad |
| `gripper.left` / `gripper.right` | 1 | 原始夹爪值，用 `gripper.closed/open` 换算 |
| `dex_hand_joint.left` / `.right` | 1–24 | 原始手部关节值 |
| `eef_pose.left` / `.right` | 恰好 7 | x、y、z + 四元数（`quaternion_order`） |
| `leg_joint.left` / `.right` | 1–6 | |
| `waist` | 1–3 | yaw、pitch、roll（取前缀） |
| `head` | 1–2 | yaw、pitch（取前缀） |
| `torso` | 1–6 | 由数据集定义的通道，按原样存储；需要提供 `torso_contract=dict(state=, action=, units=, frame=)` |

规则：

- **单臂机器人使用 `left` 字段。** 这是预训练数据的约定。
- 单臂、双臂、末端执行器控制和人形机器人的完整映射示例见 `docs/EXAMPLES.md` 和 `configs/posttrain/examples/`。
- 同一个数据集可以混合不同宽度的录制数据（例如带腿和不带腿的人形机器人）：`EMBODIMENT = {state width: mapping, ...}` 会按 episode 选择对应的映射。
- `state` 和 `action` 必须声明相同的字段。
- `arm_control_mode='joint'` 训练关节目标（+ 夹爪 / 手 / ……）；`'eef'` 则训练末端执行器位姿来代替手臂关节。请选择你的控制器实际执行的那种。关节模式最简单，也是参考后训练所采用的模式。
- 末端执行器位姿必须表示在**一个在动作块期间不会移动的坐标系**中。预训练使用的是动作块起点时的相机坐标系；机器人基座坐标系同样可行（此时模型会在后训练中学会这一约定）。如果你的手臂基座会随腰部或躯干移动，请在训练前把位姿转换到这样的坐标系中，并以同样的方式把预测结果转换回来——动作块中的每一步都使用动作块起点时的变换。加载器本身不会应用相机外参。
- 相机：所有列出相机的画面会先缩放到同一高度，再从左到右拼接，最后缩放到 `MODEL_VIDEO_W x MODEL_VIDEO_H`（默认 448 x 256）。发布的模型在预训练中见过多种相机布局；只用一个头部视角或腕部视角也可以。

## 3. 窗口布局

对于从第 `t` 帧开始、预测时域（horizon）为 `H`（默认 32）、视频比率为 `r`（默认 4）的窗口：

- 状态：第 `t` 帧（模型输入），另附 `t … t+H-1` 作为参考；
- 动作目标：parquet 的第 `t+1 … t+H` 行（下一步协议，next-step protocol）；
- 视频：第 `t, t+r, …, t+H` 帧（共 `H/r + 1` 帧；第 `t` 帧是观测，其余是模型要学习预测的未来帧）。由于视频 VAE 在时间维上压缩 4 倍，`H` 必须是 `4·r` 的倍数。

使用 30 Hz 数据和默认设置时，对应 32 个动作（约 1.07 s），视频为 7.5 Hz。模型知道两路数据流的物理时钟（FPS-aware RoPE），因此其他频率（例如 15 或 50 Hz）也可以使用，但 `meta/info.json` 中的 fps 必须正确。

## 4. 归一化统计

每个本体都需要自己的 q01/q99 统计量，并且要在训练实际会看到的窗口上计算：

```bash
python tools/compute_uas_stats.py --config configs/posttrain/my_robot.py --output data/my_robot_stats.json
```

该文件会记录 UAS 布局、控制模式和预测时域。只要你修改了映射、`arm_control_mode`、`ACTION_HORIZON` 或数据，就要重新计算。数值会用这些边界缩放到 [-1, 1]（夹爪开合度保持自身的 0..1 尺度）。

## 5. 训练前检查映射

```python
from mmengine.config import Config
from kairos.datasets import build_dataset
cfg = Config.fromfile('configs/posttrain/my_robot.py')
ds = build_dataset(cfg.data.train)
s = ds[0]
print(len(ds), s['prompt'])
print(s['robot_action_mask'][0].nonzero().flatten())   # the UAS dimensions you supervise
s['video'][0].save('first_frame.png')                  # what the model sees
```
