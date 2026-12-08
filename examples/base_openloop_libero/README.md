English | [简体中文](README_zh.md)

# Base model: open-loop action error on LIBERO

## 1. Purpose and input

Checks that **Kairos3.2-WAM-14B-Base** loads and predicts correctly on your machine, and gives reference
numbers to align another implementation against. The base model predicts LIBERO end-effector actions
directly in OmniUAS without additional post-training.

`input/` holds 32 windows from the public LIBERO-10 set (`IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`,
first episode of 8 tasks, frames 0 / 40 / 80 / 120), with the actions converted to absolute end-effector
targets in OmniUAS format:

| File | Contents |
|---|---|
| `windows.npz` | `image`, `wrist_image`: `[32, 256, 256, 3]` uint8 RGB (agent view, wrist) at frame t; `eef_pose`: `[32, 7]` end-effector pose `[x, y, z, qx, qy, qz, qw]` in the robot base frame (m); `gripper_open`: `[32, 1]` openness, 0 = closed, 1 = open; `gt_eef_target`, `gt_gripper_open`: the recorded actions t+1 .. t+36, `[32, 36, 7]` and `[32, 36, 1]` |
| `prompts.json` | the task instruction of each window |
| `windows.json` | source episode index, frame and task of each window |
| `libero_uas_stats.json` | the OmniUAS normalization statistics for LIBERO |
| `meta/info.json` | the control rate (20 Hz) |

`config.py` is the model definition with the LIBERO camera / state / action mapping, 512 × 256 input canvas
and 36-step chunks (one video frame every 3 action steps).

## 2. Run

With the model environment of the repository README, download and verify the Base bundle:

```bash
python scripts/download_models.py --model base
source checkpoints/base.env
python examples/base_openloop_libero/run.py
```

One GPU with 80 GB; about 3 minutes to load and 2 s per window on an A800.

## 3. Expected result

`output/metrics.json` and `output/predictions.npz` (per field `[32, 36, n]`, in the units above) are written
and the errors are printed. Compare them with the reference below, measured with the same command on an A800:

| Error vs. recorded actions (mean absolute, 32 windows × 36 steps) | Reference |
|---|---|
| end-effector position | 0.0417 m |
| end-effector quaternion | 0.0304 |
| gripper openness | 0.1000 |
| L1 over both fields | 0.0676 |

GPU kernels are not bit-deterministic, so the numbers differ slightly between runs and GPUs; a correct setup
reproduces the table within about 2 %. Matching individual predictions also requires the noise sampling of
`kairos.inference.policy` (seed 0).
