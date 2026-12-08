[English](INFERENCE.md) | 简体中文

# 推理

## 1. Python API

```python
from kairos.inference.policy import KairosPolicy

policy = KairosPolicy('configs/posttrain/my_robot.py', 'work/my_robot/step-15000-ema.safetensors')

out = policy.predict(
    images={'observation.images.top': rgb},          # HxWx3 uint8 RGB per camera of the embodiment
    state={'observation.state': state_vector},       # the current state, same columns as in training
    prompt='put the cup on the plate',
    seed=0,
)
out['fields']['arm_joint.left']    # [H, 7] absolute joint targets for t+1 .. t+H
out['fields']['gripper.left']      # [H, 1] raw gripper command (mapped back from openness)
out['columns']['action']           # [H, D] in your dataset's action layout, NaN where nothing is mapped
out['uas']                         # [H, 256] raw normalized model output
```

策略的所有信息都从后训练配置中读取：本体映射、图像尺寸、预测时域（horizon）、fps 以及归一化统计。请传入训练该 checkpoint 时所用的同一份配置。模型开关（一步视频、联合去噪（co-denoising）、UAS 输入掩码）从 checkpoint 元数据中读取。

解码回原生单位：

- 绝对量槽位（手臂 / 腿 / 手部关节）做反归一化；
- 夹爪开合度通过本体的 `gripper.closed/open` 值映射回去；
- 相对量槽位（末端执行器位姿、腰部、头部）会加到你传入的状态上，该状态即动作块的起点。请保留这一状态，不要用之后的状态来解码。

## 2. 执行动作块

模型预测未来 `H` 步（默认 30 Hz 下 32 步，约 1 s）。常见的循环写法：

```python
while not done:
    out = policy.predict(images=cameras(), state=read_state(), prompt=task)
    for target in out['columns']['action'][:K]:       # execute the first K steps, then re-plan
        send(target)
        wait(1 / fps)
```

在 30 Hz 下，`K` 取 8 到 24 是比较合理的尝试范围；`K` 越小反应越快，`K` 越大动作越平滑，模型调用次数也越少。在 A800 上单次调用的延迟约为 0.5–0.7 s（5 个去噪步、单个 448 x 256 视角、含文本编码器），因此要么在上一个动作块执行期间异步进行推理，要么在调用期间让机器人暂停。

## 3. 默认值与可调参数

| | 默认值 | 说明 |
|---|---|---|
| `num_inference_steps` | 5 | 动作流的 flow-matching 步数 |
| `sigma_shift` | 5.0 | 与训练一致 |
| classifier-free guidance | 关闭（scale 1） | |
| `seed` | 0 | 固定种子可使运行结果可复现 |

显存：BF16 下约占用 30 GB GPU 显存（DiT 5.3B + 文本编码器 9B + VAE）。

## 4. 在留出的 episode（回合）上做开环检查

```bash
python tools/eval_openloop.py --config configs/posttrain/my_robot.py \
    --checkpoint work/my_robot/step-15000-ema.safetensors --episodes 180-199 --output eval.json
```

该命令每隔 `--stride` 帧取一个窗口，按字段报告预测动作与记录动作之间的平均绝对误差（原生单位，例如关节为 rad）。为了得到公平的数值，请把这些 episode 排除在训练之外（在数据集配置中设置 `episodes=[...]`）。
