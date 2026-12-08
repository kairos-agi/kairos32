English | [简体中文](EXAMPLES_zh.md)

# Embodiment examples

Kairos represents every robot in one 256-dimensional unified action space (UAS-256, `docs/DATA.md`).
You do not reshape your data: a post-training config only says **which columns of your LeRobot
dataset go into which UAS slots**. Slots you do not fill are masked and ignored.

Ready-to-edit configs are in `configs/posttrain/examples/`. Each one is the full post-training config
(`configs/posttrain/example_lerobot.py`) with only the `EMBODIMENT` block changed; copy the closest one,
fix the column indices and camera names to match your `meta/info.json`, and you are done.

| Example | Robot | Fills these UAS slots |
|---|---|---|
| `single_arm_6dof_gripper.py` | one 6-DoF arm + gripper | arm 0–5, gripper 32 |
| `single_arm_7dof_eef.py` | one 7-DoF arm, end-effector control | eef pose 14–22, gripper 32 |
| `dual_arm_6dof_gripper.py` | two 6-DoF arms + grippers (ALOHA style) | arm 0–5 and 7–12, grippers 32–33 |
| `dual_arm_7dof_gripper.py` | two 7-DoF arms + grippers, head, waist | arm 0–13, grippers 32–33, waist 130–131, head 135–136 |
| `humanoid_unitree_g1.py` | humanoid: arms, dexterous hands, (legs, waist, torso) | arm 0–13, hands 34–39 / 58–63, (legs 150–161, waist 130–132, torso 144–146) |
| `libero.py` | LIBERO / LIBERO-Plus Franka Panda (OSC control), after `tools/convert_libero.py` | eef pose 14–22, gripper 32 |

`python tests/test_examples.py` checks every example: it builds synthetic recordings in the documented
column layout, encodes them as in training and decodes them as in inference, and verifies the round trip.

## How to read a mapping

```python
state={
    'arm_joint.left': ('observation.state', [0, 1, 2, 3, 4, 5]),   # field: (parquet column, indices in it)
    'gripper.left':   ('observation.state', [6]),
},
```

- The **field** names a UAS slot and a side. The **indices** pick values out of a parquet column, in order.
- `state` describes the observation at time t, `action` the command at t; declare the same fields in both.
- Fewer values than a slot holds is fine: a 6-DoF arm fills arm slots 0–5 and slot 6 stays masked; a
  6-joint hand fills 6 of the 24 hand slots.

## Conventions that matter

1. **A single arm uses the `left` fields.** This is how the single-arm robots of pre-training were stored.
2. **Joint order inside a field is kept as given.** The model learns the order of your robot; keep it
   identical between state and action and between training and deployment.
3. **Grippers are converted to openness** 0 (closed) … 1 (open) with `gripper=dict(closed=…, open=…)`
   given in your raw units. State and action must use the same convention.
4. **Joints, hands and legs are absolute targets.** End-effector pose, waist and head are learned
   relative to the state at the chunk start; the policy adds the current state back, so it returns
   absolute targets in all cases.
5. **End-effector poses** need 7 numbers (`x, y, z` + quaternion; `quaternion_order='xyzw'` or `'wxyz'`)
   in a frame that does not move during a chunk (e.g. a fixed robot base). Use `arm_control_mode='eef'`;
   the model then predicts poses instead of arm joints.
6. **Waist and head** take a prefix of (yaw, pitch, roll) and (yaw, pitch). If your recording stores
   them in another order, list the indices in UAS order (the G1 example stores waist as yaw, roll,
   pitch and maps it with `[26, 28, 27]`).
7. **Torso** holds up to 6 dataset-defined channels stored as given (e.g. root roll, pitch, yaw rate).
   You must describe them with `torso_contract=dict(state=…, action=…, units=…, frame=…)`.
8. **Mixed recordings.** If one dataset contains episodes of different widths (e.g. the G1 with and
   without legs), give `EMBODIMENT = {width: mapping, ...}`; each episode is matched by the width of
   the first state column. All variants share cameras and control mode.
9. **Cameras** are resized to a common height and concatenated left to right, in the order listed.
   Prefer the views you will have at deployment; the first camera should be the main (head or
   third-person) view, which is also the view used for latent-action extraction (`docs/LATENTS.md`).

## LIBERO

`libero.py` post-trains the Base model on the four LIBERO suites at once (spatial, object, goal, 10) and is
evaluated closed-loop in the LIBERO simulator with `tools/eval_libero.sh`. Following the steps below reproduces a
**97.6% average success rate** (step 15000, raw weights; table at the end of this section).

> **This is a pipeline check.** The run uses a small global batch (64) and is not fully
> converged: libero_10 and the EMA weights are still improving at step 15000. Use it to verify that data
> conversion, statistics, latents, training and inference are set up correctly; an average within about a point of
> 97.6 means they are.

### Data

The example uses the LIBERO LeRobot sets of IPEC-COMMUNITY on Hugging Face
(`IPEC-COMMUNITY/libero_{spatial,object,goal,10}_no_noops_1.0.0_lerobot`): LeRobot v2.1, one mp4 per episode and
camera, recorded at the true 20 Hz control rate. Other LIBERO uploads
(`lerobot/libero`, `physical-intelligence/libero`, `HuggingFaceVLA/libero`) hold the same 1693 episodes but declare
10 fps and use LeRobot v3.0 or images inside parquet files; the dataset reader here needs v2.x with videos, and the
model's physical-time position encoding needs the true frame rate.

**Why a conversion step.** LIBERO stores the robosuite OSC_POSE *command* of every step: a position and
rotation-vector increment normalized to [-1, 1], plus a gripper command. Kairos learns absolute end-effector
targets (expressed relative to the chunk start). `tools/convert_libero.py` rebuilds the target that each command
asked for, with LIBERO's controller limits (0.05 m, 0.5 rad):

```
p_target[j] = p[j-1] + 0.05 * clip(cmd_xyz[j-1], -1, 1)
R_target[j] = Exp(0.5 * clip(cmd_rotvec[j-1], -1, 1)) @ R[j-1]
```

and writes four columns next to the original ones: `observation.eef_pose` and `action.eef_target`
(`x, y, z, qx, qy, qz, qw`), `observation.gripper_open` (first finger joint / 0.04 m) and `action.gripper_open`
(command as openness). The published LeRobot sets use gripper commands 1 = open / 0 = close, LIBERO-Plus and raw
robosuite use -1 = open / +1 = close; the tool detects which one from the values (`--gripper-action` to force it).

**Broken video.** The tool also decodes every video once. One file in the published sets cannot be decoded (the
wrist video of libero_goal episode 82, corrupt at the source); the tool leaves that episode out and records it in
`meta/kairos_excluded_episodes.json`. Without this, training stops with a PyAV `InvalidDataError` when it first
samples the episode.

**Settings** (already in `libero.py`): agent-view and wrist cameras side by side (512 x 256), 20 Hz data with
36-step action chunks (1.8 s) and one video frame every 3 action steps, end-effector control, single arm on the
left slots; the four roots are sampled equally (`task_balance='root'`). One UAS statistics file and one latent
statistics file cover all four suites.

### Prepare and train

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

Training takes about 2.6 s per step on 32 A800 GPUs (about 11 hours for 15000 steps). `step-N.safetensors` and
`step-N-ema.safetensors` are written every 1000 steps and a full resume state every 3000 steps (about 750 GB in
total). On a different number of GPUs keep `GLOBAL_BATCH = 64`; it must be divisible by the GPU count. The learning
rate is constant after a 250-step warm-up, so a run interrupted and resumed from a saved state follows the same
schedule.

### Evaluate in the simulator

The model returns absolute targets (`action.eef_target`, `action.gripper_open`). To drive robosuite's OSC_POSE
controller, `tools/eval_libero.py` turns each target back into a command against the *current* state:
`clip((p_target - p) / 0.05, -1, 1)`, `clip(rotvec(R_target @ R^T) / 0.5, -1, 1)` and gripper `1 - 2 * openness`
(robosuite: -1 open, +1 close).

The clients need a separate LIBERO simulator environment: the
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) package with robosuite 1.4.0, MuJoCo 2.3.7, bddl 1.0.1
and PyTorch (reference: Python 3.10, numpy 1.26.4, torch 2.6.0), rendering with EGL on the GPU. The LIBERO
environment created by `scripts/setup_env.sh` can be used directly: `LIBERO_PYTHON=tools/closed_loop_benchmarks/env/prefixes/libero/bin/python` and
`LIBERO_CONFIG_PATH=tools/closed_loop_benchmarks/env/config/libero`. The model servers run in the model environment, with the same `KAIROS_*` variables as for training
(`KAIROS_DATA` must point at the converted roots: the server reads the 20 Hz action clock from them).

```bash
LIBERO_PYTHON=/path/to/libero-env/bin/python \
  bash tools/eval_libero.sh work/libero/step-15000.safetensors eval/step-15000
python tools/eval_libero.py summarize eval/step-15000      # again at any time; also written to summary.json
```

Protocol: the official fixed initial states, 10 tasks x 50 episodes per suite (2000 episodes); 10 no-op steps after
reset; both cameras rotated by 180 degrees as in the LeRobot sets; 16 of the 36 actions of each chunk executed
before the next policy call; step limits 220 / 280 / 300 / 520 (spatial / object / goal / 10). On one node with
eight 80 GB GPUs (one model server and two clients per GPU) a suite takes about 25-30 minutes.

### Reference results

Success rate (%) per suite, 500 episodes each, at step 15000 of the run above. Raw = `step-15000.safetensors`,
EMA = `step-15000-ema.safetensors`.

| step | weights | spatial | object | goal | 10 | average |
|---|---|---|---|---|---|---|
| 15000 | raw | 99.8 | 98.6 | 97.0 | 95.0 | **97.60** |
| 15000 | EMA | 98.8 | 100.0 | 96.2 | 93.6 | 97.15 |

How to read it:
* **97.6% average (raw weights)** is the number to compare with; the EMA weights are close behind (97.15).
* The run is not fully converged; a longer run or a larger batch would likely go higher, especially on libero_10.
* Repeated evaluations of one checkpoint can differ by a few episodes per suite because GPU inference is not
  bit-exact.
* An episode whose policy call fails is recorded as an error, not as a failure, and is left out of the rate; the
  summary lists errors per suite. Re-running the same `tools/eval_libero.sh` command evaluates only those episodes
  again.

`python tests/test_libero_convert.py` checks the conversion against reference targets on synthetic
episodes.

## Checklist for a new robot

1. Open `meta/info.json` and note the column names, widths and fps.
2. Write the mapping (start from the closest example) and check it on one sample:
   ```python
   from mmengine.config import Config
   from kairos.datasets import build_dataset
   ds = build_dataset(Config.fromfile('configs/posttrain/my_robot.py').data.train)
   s = ds[0]
   print(s['robot_action_mask'][0].nonzero().flatten())   # the UAS dims you supervise
   ```
3. Compute the normalization statistics (`tools/compute_uas_stats.py`) and the latents
   (`tools/extract_latents.py`, `tools/compute_latent_stats.py`).
4. Train, then run `tools/eval_openloop.py` on held-out episodes; per-field errors in your own units
   quickly reveal a wrong index or gripper convention.
