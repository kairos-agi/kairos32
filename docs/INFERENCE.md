English | [简体中文](INFERENCE_zh.md)

# Inference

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

The policy reads everything from the post-training config: the embodiment mapping, image size,
horizon, fps and the normalization stats. Pass the same config that trained the checkpoint. The
model switches (one-step video, co-denoising, UAS input mask) are read from the checkpoint metadata.

Decoding back to native units:

- absolute slots (arm / leg / hand joints) are de-normalized;
- the gripper openness is mapped back with the `gripper.closed/open` values of the embodiment;
- relative slots (end-effector pose, waist, head) are added to the state you passed in, which is the
  chunk start. Keep that state; do not decode with a later one.

## 2. Executing a chunk

The model predicts `H` future steps (32 at 30 Hz by default, ~1 s). A common loop:

```python
while not done:
    out = policy.predict(images=cameras(), state=read_state(), prompt=task)
    for target in out['columns']['action'][:K]:       # execute the first K steps, then re-plan
        send(target)
        wait(1 / fps)
```

`K` between 8 and 24 at 30 Hz is a reasonable range to try; smaller `K` reacts faster, larger `K` is
smoother and needs fewer model calls. The latency of one call is about 0.5–0.7 s on an A800 (5 denoising
steps, one 448 x 256 view, text encoder included), so either run inference asynchronously while the
previous chunk executes, or pause the robot during the call.

## 3. Defaults and knobs

| | Default | Notes |
|---|---|---|
| `num_inference_steps` | 5 | flow-matching steps for the action stream |
| `sigma_shift` | 5.0 | as in training |
| classifier-free guidance | off (scale 1) | |
| `seed` | 0 | fixed seeds make runs reproducible |

Memory: about 30 GB of GPU memory in BF16 (DiT 5.3B + text encoder 9B + VAE).

## 4. Open-loop check on held-out episodes

```bash
python tools/eval_openloop.py --config configs/posttrain/my_robot.py \
    --checkpoint work/my_robot/step-15000-ema.safetensors --episodes 180-199 --output eval.json
```

This reports the mean absolute error between predicted and recorded actions per field (native units,
e.g. rad for joints) on windows every `--stride` frames. Keep those episodes out of training
(`episodes=[...]` in the dataset config) for a fair number.
