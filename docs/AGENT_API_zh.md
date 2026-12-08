[English](AGENT_API.md) | 简体中文

# Agent 接口

Kairos 3.2 的定位是 Agent 的物理执行器：由规划器（带工具调用的 LLM，或你自己的代码）决定下一步*做什么*，并把它表述为任意粒度的指令；Kairos 把当前观测和这条指令转换为一个动作块；再由规划器决定先执行其中多少步，然后重新观察。本页定义这一循环的标准接口。它适用于你用 Kairos 后训练过的任何机器人：相机、状态列和动作列均沿用你的后训练配置。

接口分为两层，都位于 [`kairos/agent/`](../kairos/agent)：

| 层 | 调用方 | 内容 |
|---|---|---|
| **Agent 工具**（`kairos.agent.tools`） | 你的 Agent | `get_wam_status`、`observe_robot`、`propose_wam_actions`、`execute_chunk`，并附带用于 function calling 的 JSON schema |
| **模型服务**（`kairos.agent.server`） | Agent 工具（或任意客户端） | 封装单个后训练 checkpoint 的 HTTP 接口：`GET /health`、`POST /predict` |

```mermaid
sequenceDiagram
    participant A as Agent
    participant T as KairosAgentTools
    participant S as Kairos service
    participant R as Robot adapter
    A->>T: get_wam_status()
    T->>S: GET /health
    S-->>T: model, embodiment, horizon
    T-->>A: ready
    A->>T: observe_robot()
    T->>R: observe()
    T-->>A: observation_id, state
    A->>T: propose_wam_actions(observation_id, instruction)
    T->>S: POST /predict (images, state, instruction)
    S-->>T: action chunk [horizon, D]
    T-->>A: goal_id, preview (nothing moved)
    A->>T: execute_chunk(observation_id, goal_id, steps=k)
    T->>R: execute(first k rows)
    T->>R: observe()
    T-->>A: confirmed_rows, new observation_id
```

## 1. 快速上手

**启动模型服务**（一张 GPU；每个进程加载一个 checkpoint）：

```bash
python -m kairos.agent.server --config configs/posttrain/my_robot.py \
    --checkpoint work/my_robot/step-15000-ema.safetensors --port 8000
curl http://localhost:8000/health
```

**接入你的机器人。** 机器人适配器是你唯一需要编写的代码：两个方法，使用你后训练配置中的相机名和列名。

```python
import numpy as np
from kairos.agent.client import KairosClient
from kairos.agent.tools import KairosAgentTools, RobotRejected

class MyRobot:
    def observe(self):
        return {'images': {'observation.images.front': front_rgb(), 'observation.images.wrist': wrist_rgb()},
                'state': {'observation.state': read_joints_and_gripper()}}       # HxWx3 uint8, vectors

    def execute(self, chunk):
        # chunk['actions'][column]: [k, D] in your dataset's units and layout; chunk['fields'][field]: [k, n];
        # play the k rows at chunk['action_fps'] and return when done (raise RobotRejected if nothing moved).
        for row in chunk['actions']['action']:
            send_joint_targets(row)
        return {'confirmed_rows': chunk['steps'], 'episode_done': False}

tools = KairosAgentTools(KairosClient('http://gpu-host:8000'), MyRobot())
```

**用代码驱动**——例如离物体较远时给出粗粒度的任务指令，接近接触时改用更短的动作块和更细的指令：

```python
obs = tools.observe_robot()
goal = tools.propose_wam_actions(obs['observation_id'], 'put the cup on the plate')
res = tools.execute_chunk(obs['observation_id'], goal['goal_id'], steps=16)
goal = tools.propose_wam_actions(res['observation_id'], 'grasp the cup handle')
res = tools.execute_chunk(res['observation_id'], goal['goal_id'], steps=4)
```

**或者把这些工具交给 LLM。** `tools.schemas()` 以 JSON schema 形式列出这四个工具（`name`、`description`、`input_schema`，即 Anthropic Messages API 的格式；`kairos.agent.tools.openai_tools()` 给出 OpenAI function calling 的格式）。对模型发出的每个工具调用，用 `tools.call(name, arguments)` 执行并返回结果，结果始终是一个 JSON 对象：

```python
for call in tool_calls_of(response):                 # your LLM client
    result = tools.call(call.name, call.arguments)   # never raises; errors come back as data
    send_tool_result(call.id, result)
```

如果不想单独部署服务，可以用 `kairos.agent.client` 中的 `LocalWam(KairosPolicy(config, checkpoint), checkpoint, config)`，把进程内的模型接入同一套工具。

## 2. Agent 工具

| 工具 | 输入 | 成功时的输出 |
|---|---|---|
| `get_wam_status` | `{}` | `ready`、`protocol`、`model`（checkpoint 名称、大小、header SHA-256、开关）、`embodiments`（相机、状态 / 动作列及其宽度、动作字段）、`horizon`、`action_fps`、`halted` |
| `observe_robot` | `include_images`（bool，默认 `false`） | `observation_id`、`state` {column: vector}、`cameras`；若设置 `include_images`，另有 `images` {camera: base64 JPEG} |
| `propose_wam_actions` | `observation_id`、`instruction`（字符串）、`seed`（int，默认 0） | `goal_id`、绑定的 `observation_id`、`instruction`、`horizon`、`action_fps`、`shape` {column: [horizon, D]}、`preview`（每列的第一行）、`checkpoint`、`elapsed_s` |
| `execute_chunk` | `observation_id`、`goal_id`、`steps`（1..horizon） | `action_id`、`requested_rows`、`confirmed_rows`、`episode_done`、新的 `observation_id` 及其 `state` |

每个结果都带有 `success` 和 `action_sent`（是否向机器人下发了指令：前三个工具为 `false`，有行被执行后为 `true`，无法确定时为 `null`）。

**规则。**
- *在 `execute_chunk` 之前什么都不会动。* 提议（proposal）只是候选；Agent 可以检查它、丢弃它，或者换一条指令或 seed 重新请求。
- *目标与其观测绑定。* `execute_chunk` 只会在最新的观测上执行目标，也就是该目标被提议时所依据的那个观测。任何一次执行之后，都要重新观测（它会返回新的 `observation_id`），再从那里提议。
- *任意粒度，随时可变。* 指令可以是完整任务、子任务或原子动作，并且每次调用之间都可以变化；Kairos 在预训练中使用了覆盖这三种粒度的指令树。
- *部分执行。* `steps` 可以取 1 到预测时域（horizon）之间的任意值：接近接触时短一些，在自由空间中长一些。无论如何，Kairos 都会预测完整的动作块。
- *结果未知时终止 episode（回合）。* 如果机器人适配器的失败方式导致状态未知，结果为 `execution_unknown`，之后的执行都会返回 `halted`，直到创建新的 `KairosAgentTools`。

## 3. 错误

失败以返回值的形式给出，而不是抛出异常：`{"success": false, "code", "message", "recovery", "action_sent"}`。`recovery` 是写给 Agent 看的一行提示。

| `code` | 触发条件 | `action_sent` |
|---|---|---|
| `wam_unavailable` | 服务不可达 / 未就绪 | `false` |
| `protocol_mismatch` | 服务使用的协议版本不同 | `false` |
| `invalid_argument` | id 未知、指令为空、`steps` 越界、缺少相机或列 | `false` |
| `stale_observation` | 目标并非来自最新观测 | `false` |
| `unknown_goal` | goal id 从未发出过（或已被淘汰；只保留最近 32 个） | `false` |
| `prediction_failed` | 模型在预测时抛出异常 | `false` |
| `robot_error` | 适配器抛出 `RobotRejected`（什么都没动），或 `observe()` 失败 | `false` |
| `execution_unknown` | 适配器在 `execute` 中抛出其他任何异常 | `null` |
| `halted` | 出现 `execution_unknown` 之后的任何执行 | `false` |
| `episode_done` | 适配器报告 `episode_done` 之后的执行 | `false` |

## 4. 模型服务（HTTP）

`GET /health`（无请求体）-> `200`：

```json
{"ready": true, "protocol": "kairos-wam-agent-v1",
 "model": {"checkpoint": "step-15000-ema.safetensors", "checkpoint_bytes": 21173398096,
           "checkpoint_header_sha256": "...", "config": "my_robot.py",
           "switches": {"simple_wam": {...}, "co_denoise": {...}, "uas_input_mask": {...}}},
 "embodiments": [{"name": "my_robot", "cameras": ["observation.images.front", "observation.images.wrist"],
                  "arm_control_mode": "joint", "state": {"observation.state": 7}, "action": {"action": 7},
                  "action_fields": {"arm_joint.left": 6, "gripper.left": 1}, "gripper": {"closed": 0.0, "open": 0.08}}],
 "horizon": 32, "action_fps": 30.0, "denoising_steps": 5, "image_size": [448, 256]}
```

`POST /predict` -> `200`：

```json
request:  {"instruction": "put the cup on the plate", "seed": 0,
           "images": {"observation.images.front": "<base64 PNG/JPEG>", "observation.images.wrist": "<...>"},
           "state":  {"observation.state": [0.01, -0.52, ...]}}
response: {"protocol": "kairos-wam-agent-v1", "checkpoint": "step-15000-ema.safetensors",
           "instruction": "...", "seed": 0, "horizon": 32, "action_fps": 30.0, "elapsed_s": 0.41,
           "actions": {"action": [[...], ... 32 rows]},
           "fields":  {"arm_joint.left": [[...]], "gripper.left": [[...]]}}
```

错误：请求格式错误或缺少相机 / 列时返回 `400`，路径未知时返回 `404`，模型出错时返回 `500`；响应体为 `{"error": message, "code": ...}`。请求逐个串行处理。

## 5. 数据约定

- **图像**：RGB，尺寸不限，`/health` 中列出的每个相机各一张；服务端会完全按照后训练时的方式缩放并拼接。可以是 Base64 PNG（无损，客户端默认）或 JPEG。
- **状态**：该本体的数据集列（`/health` -> `state`），即当前帧的原始值。
- **动作**：`actions` 使用你数据集的动作列和单位（绝对关节目标；末端执行器位姿与状态处于同一坐标系；夹爪使用你原始的开 / 合取值范围）；你的本体没有映射的索引为 `null`。`fields` 按命名字段（`arm_joint.left`、`gripper.left`、`eef_pose.right` 等）给出相同的各行。第 `i` 行是观测之后第 `i + 1` 个控制步的目标，频率为 `action_fps`。
- **预测时域与频率**：来自后训练配置（`ACTION_HORIZON`、数据集的 fps）。
- **可复现性**：相同的观测、指令和 `seed` 会得到相同的动作块，仅受 GPU 浮点运算非确定性的影响。
