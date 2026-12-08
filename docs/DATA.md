English | [简体中文](DATA_zh.md)

# Preparing your data

Kairos is post-trained on robot demonstrations stored as a **LeRobot v2.0 / v2.1** dataset on
local disk: one parquet file and one mp4 per camera for each episode, plus `meta/info.json`,
`meta/episodes.jsonl` and (optionally) `meta/tasks.jsonl`. For LeRobot v3 datasets (several
episodes per file), convert to v2.1 first.

What the loader needs:

| | Requirement |
|---|---|
| Frame rate | One `fps` for the parquet rows and the videos (`meta/info.json`). All roots of one run share it. |
| State / action | Numeric columns in the parquet, for example `observation.state` and `action`. Row `t` of the state is the observation at frame `t`; row `t` of the action is the command issued at frame `t`. |
| Videos | `videos/chunk-XXX/<camera key>/episode_XXXXXX.mp4`, at least as long as the parquet. decord is used when it can decode the file, PyAV otherwise (e.g. AV1). |
| Instruction | `tasks` of each episode in `meta/episodes.jsonl` (text, or an index into `meta/tasks.jsonl`). Pass `prompt=...` to the dataset to use one fixed instruction instead. |

## 1. The unified action space (UAS-256)

The model reads and predicts one 256-dimensional vector per time step, the same for every robot.
Each robot fills only the slots it has; the rest are masked out of the loss and (for the released
checkpoint) zeroed on the model input. Slot layout (zero-based indices):

| Slot | Indices | Content | Action is |
|---|---|---|---|
| `arm_joint` | 0–13 | left arm joints 0–6, right arm joints 7–13 (rad) | absolute target |
| `eef_pose` | 14–31 | per arm: xyz + rotation (6D, first two columns of the rotation matrix) | delta to the chunk start |
| `gripper` | 32–33 | left / right openness, 0 = closed, 1 = open | absolute |
| `dex_hand_joint` | 34–81 | left hand 34–57, right hand 58–81, up to 24 joints each, left aligned | absolute |
| `ego_hand_geometry` | 82–129 | human hand geometry (pre-training only) | – |
| `waist` | 130–134 | yaw, pitch, roll (+2 auxiliary) | delta to the chunk start |
| `head` | 135–136 | yaw, pitch | delta to the chunk start |
| `chassis` | 137–143 | base pose (not exposed by this loader) | – |
| `torso` | 144–149 | dataset defined (e.g. root roll, pitch, yaw rate) | as given |
| `leg_joint` | 150–161 | left legs 150–155, right 156–161 | absolute |
| `smpl_*` | 162–237 | human body (pre-training only) | – |
| reserved | 238–255 | – | – |

"Delta to the chunk start" means: for a chunk predicted at time `t`, every target `t+1 … t+H` is
expressed relative to the observed state at `t` (position difference; rotation `R_target · R_tᵀ`).
The policy converts it back to absolute values for you (`docs/INFERENCE.md`).

## 2. Mapping your columns: the `embodiment` dict

In your copy of `configs/posttrain/example_lerobot.py`:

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

Each entry is `field: (parquet column, list of indices in that column)`. Supported fields:

| Field | Indices | Notes |
|---|---|---|
| `arm_joint.left` / `arm_joint.right` | 1–7 | joint positions in rad |
| `gripper.left` / `gripper.right` | 1 | raw gripper value, converted with `gripper.closed/open` |
| `dex_hand_joint.left` / `.right` | 1–24 | raw hand joint values |
| `eef_pose.left` / `.right` | exactly 7 | x, y, z + quaternion (`quaternion_order`) |
| `leg_joint.left` / `.right` | 1–6 | |
| `waist` | 1–3 | yaw, pitch, roll (prefix) |
| `head` | 1–2 | yaw, pitch (prefix) |
| `torso` | 1–6 | dataset-defined channels, stored as given; needs `torso_contract=dict(state=, action=, units=, frame=)` |

Rules:

- **A single-arm robot uses the `left` fields.** This is the convention of the pre-training data.
- Worked mappings for single-arm, dual-arm, end-effector and humanoid robots: `docs/EXAMPLES.md` and
  `configs/posttrain/examples/`.
- One dataset may mix recordings of different widths (e.g. a humanoid with and without legs):
  `EMBODIMENT = {state width: mapping, ...}` picks the mapping per episode.
- `state` and `action` must declare the same fields.
- `arm_control_mode='joint'` trains joint targets (+ gripper / hands / ...); `'eef'` trains end-effector
  poses instead of arm joints. Pick the one your controller executes. Joint mode is the simplest and the
  one the reference post-training used.
- End-effector poses must be expressed in **one frame that does not move during a chunk**. Pre-training used
  the camera frame at the chunk start; the robot base frame also works (the model then learns that convention
  in post-training). If your arm base moves with a waist or torso, convert the poses to such a frame before
  training, and convert the predictions back the same way, using the transform of the chunk start for every
  step of the chunk. The loader does not apply camera extrinsics itself.
- Cameras: the frames of all listed cameras are resized to a common height, concatenated left to right and
  resized to `MODEL_VIDEO_W x MODEL_VIDEO_H` (default 448 x 256). The released model saw many camera layouts
  in pre-training; one head or wrist view works.

## 3. Window layout

For a window starting at frame `t` with horizon `H` (default 32) and video ratio `r` (default 4):

- state: frame `t` (the model input), plus `t … t+H-1` for reference;
- action targets: parquet rows `t+1 … t+H` (next-step protocol);
- video: frames `t, t+r, …, t+H` (`H/r + 1` frames; frame `t` is the observation, the rest are future
  frames the model learns to predict). `H` must be a multiple of `4·r` because the video VAE compresses time by 4.

With 30 Hz data and the defaults this is 32 actions (~1.07 s) and video at 7.5 Hz. The model knows the
physical clock of both streams (FPS-aware RoPE), so other rates (e.g. 15 or 50 Hz) work, but the fps in
`meta/info.json` must be correct.

## 4. Normalization statistics

Every embodiment needs its own q01/q99 statistics, computed on exactly the windows training will see:

```bash
python tools/compute_uas_stats.py --config configs/posttrain/my_robot.py --output data/my_robot_stats.json
```

The file records the UAS layout, the control mode and the horizon. Recompute it whenever you change the
mapping, `arm_control_mode`, `ACTION_HORIZON` or the data. Values are scaled to [-1, 1] with these bounds
(gripper openness keeps its own 0..1 scale).

## 5. Checking the mapping before training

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
