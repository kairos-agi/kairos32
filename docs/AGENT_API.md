English | [简体中文](AGENT_API_zh.md)

# Agent interface

Kairos 3.2 is built to be the physical executor of an agent: a planner (an LLM with tool use, or your own
code) decides *what* to do next and phrases it as an instruction of any granularity; Kairos turns the
current observation and that instruction into an action chunk; the planner decides how much of it to run
before looking again. This page defines the standard interface for that loop. It works for any robot you
post-trained Kairos on: cameras, state and action columns are those of your post-training config.

Two layers, both in [`kairos/agent/`](../kairos/agent):

| Layer | Who calls it | What it is |
|---|---|---|
| **Agent tools** (`kairos.agent.tools`) | your agent | `get_wam_status`, `observe_robot`, `propose_wam_actions`, `execute_chunk`, with JSON schemas for function calling |
| **Model service** (`kairos.agent.server`) | the agent tools (or any client) | HTTP `GET /health`, `POST /predict` around one post-trained checkpoint |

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

## 1. Quick start

**Serve the model** (one GPU, one checkpoint per process):

```bash
python -m kairos.agent.server --config configs/posttrain/my_robot.py \
    --checkpoint work/my_robot/step-15000-ema.safetensors --port 8000
curl http://localhost:8000/health
```

**Connect your robot.** The robot adapter is the only code you write: two methods, with the camera and
column names of your post-training config.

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

**Drive it from code** -- e.g. a coarse task instruction while far from objects, then shorter chunks and a
finer instruction near contact:

```python
obs = tools.observe_robot()
goal = tools.propose_wam_actions(obs['observation_id'], 'put the cup on the plate')
res = tools.execute_chunk(obs['observation_id'], goal['goal_id'], steps=16)
goal = tools.propose_wam_actions(res['observation_id'], 'grasp the cup handle')
res = tools.execute_chunk(res['observation_id'], goal['goal_id'], steps=4)
```

**Or hand the tools to an LLM.** `tools.schemas()` lists the four tools as JSON schemas (`name`,
`description`, `input_schema`, the layout of the Anthropic Messages API; `kairos.agent.tools.openai_tools()`
gives the OpenAI function-calling layout). Execute each tool call the model makes with
`tools.call(name, arguments)` and return the result, which is always a JSON object:

```python
for call in tool_calls_of(response):                 # your LLM client
    result = tools.call(call.name, call.arguments)   # never raises; errors come back as data
    send_tool_result(call.id, result)
```

Without a separate service, `LocalWam(KairosPolicy(config, checkpoint), checkpoint, config)` from
`kairos.agent.client` plugs an in-process model into the same tools.

## 2. Agent tools

| Tool | Input | Output on success |
|---|---|---|
| `get_wam_status` | `{}` | `ready`, `protocol`, `model` (checkpoint name, size, header SHA-256, switches), `embodiments` (cameras, state / action columns and widths, action fields), `horizon`, `action_fps`, `halted` |
| `observe_robot` | `include_images` (bool, default `false`) | `observation_id`, `state` {column: vector}, `cameras`; with `include_images`, `images` {camera: base64 JPEG} |
| `propose_wam_actions` | `observation_id`, `instruction` (string), `seed` (int, default 0) | `goal_id`, the bound `observation_id`, `instruction`, `horizon`, `action_fps`, `shape` {column: [horizon, D]}, `preview` (first row per column), `checkpoint`, `elapsed_s` |
| `execute_chunk` | `observation_id`, `goal_id`, `steps` (1..horizon) | `action_id`, `requested_rows`, `confirmed_rows`, `episode_done`, the new `observation_id` and its `state` |

Every result carries `success` and `action_sent` (whether the robot was commanded: `false` for the
first three tools, `true` once rows ran, `null` if unknown).

**Rules.**
- *Nothing moves until `execute_chunk`.* A proposal is a candidate; the agent can inspect it, discard it or
  ask again with another instruction or seed.
- *A goal is bound to its observation.* `execute_chunk` runs a goal only on the latest observation, the one
  it was proposed from. After any execution, observe again (it returns the new `observation_id`) and propose
  from there.
- *Any granularity, any time.* The instruction can be a whole task, a subtask or an atomic motion, and can
  change between calls; Kairos was pre-trained on instruction trees covering all three.
- *Partial execution.* `steps` can be anything from 1 to the horizon: short near contact, longer in free
  space. Kairos predicts the whole chunk either way.
- *Unknown outcome stops the episode.* If the robot adapter fails in a way that leaves the state unknown,
  the result is `execution_unknown` and later executions return `halted` until a new `KairosAgentTools`.

## 3. Errors

Failures are returned, not raised: `{"success": false, "code", "message", "recovery", "action_sent"}`.
`recovery` is a one-line hint written for the agent.

| `code` | When | `action_sent` |
|---|---|---|
| `wam_unavailable` | service not reachable / not ready | `false` |
| `protocol_mismatch` | service speaks another protocol version | `false` |
| `invalid_argument` | unknown id, empty instruction, `steps` out of range, missing camera or column | `false` |
| `stale_observation` | the goal is not from the latest observation | `false` |
| `unknown_goal` | goal id never issued (or evicted; the last 32 are kept) | `false` |
| `prediction_failed` | the model raised during prediction | `false` |
| `robot_error` | the adapter raised `RobotRejected` (nothing moved), or `observe()` failed | `false` |
| `execution_unknown` | the adapter raised anything else during `execute` | `null` |
| `halted` | any execution after `execution_unknown` | `false` |
| `episode_done` | execution after the adapter reported `episode_done` | `false` |

## 4. Model service (HTTP)

`GET /health` (no body) -> `200`:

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

`POST /predict` -> `200`:

```json
request:  {"instruction": "put the cup on the plate", "seed": 0,
           "images": {"observation.images.front": "<base64 PNG/JPEG>", "observation.images.wrist": "<...>"},
           "state":  {"observation.state": [0.01, -0.52, ...]}}
response: {"protocol": "kairos-wam-agent-v1", "checkpoint": "step-15000-ema.safetensors",
           "instruction": "...", "seed": 0, "horizon": 32, "action_fps": 30.0, "elapsed_s": 0.41,
           "actions": {"action": [[...], ... 32 rows]},
           "fields":  {"arm_joint.left": [[...]], "gripper.left": [[...]]}}
```

Errors: `400` for a malformed request or a missing camera / column, `404` for an unknown path, `500` if
the model fails; the body is `{"error": message, "code": ...}`. Requests are served one at a time.

## 5. Data conventions

- **Images**: RGB, any size, one per camera listed in `/health`; the service resizes and concatenates them
  exactly as in post-training. Base64 PNG (lossless, the client default) or JPEG.
- **State**: the dataset columns of the embodiment (`/health` -> `state`), raw values at the current frame.
- **Actions**: `actions` uses your dataset's action columns and units (absolute joint targets, end-effector
  poses in the same frame as the state, gripper in your raw open / closed range); indices your embodiment
  does not map are `null`. `fields` gives the same rows per named field (`arm_joint.left`, `gripper.left`,
  `eef_pose.right`, ...). Row `i` is the target for `i + 1` control steps after the observation, at
  `action_fps`.
- **Horizon and rate**: from the post-training config (`ACTION_HORIZON`, the dataset fps).
- **Reproducibility**: the same observation, instruction and `seed` give the same chunk up to GPU
  floating-point nondeterminism.
