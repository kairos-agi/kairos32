# SPDX-License-Identifier: Apache-2.0
"""Open-loop action error of Kairos3.2-WAM-14B-Base on 32 LIBERO-10 windows.

    python examples/base_openloop_libero/run.py --checkpoint checkpoints/Kairos3.2-WAM-14B-Base/model.safetensors

For each window the model sees the two camera frames, the end-effector state and the task instruction at
frame t and predicts the next 36 actions (t+1 .. t+36, 20 Hz). The error is the mean absolute difference to
the recorded actions per field (end-effector pose [x, y, z, qx, qy, qz, qw]; gripper openness 0..1).
The errors are printed and written to output/metrics.json; compare them with the table in README.md.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from kairos.inference.policy import KairosPolicy  # noqa: E402

FIELDS = {'eef_pose.left': 'gt_eef_target', 'gripper.left': 'gt_gripper_open'}


def align_quaternion(pred, gt):
    """q and -q are the same orientation: flip predicted quaternions to the hemisphere of the target."""
    sign = np.sign(np.sum(pred[..., 3:] * gt[..., 3:], -1, keepdims=True))
    return np.concatenate([pred[..., :3], pred[..., 3:] * np.where(sign == 0, 1, sign)], -1)


def metrics(pred, data):
    out = {}
    for field, key in FIELDS.items():
        p, g = pred[field], data[key]
        if field.startswith('eef_pose'):
            p = align_quaternion(p, g)
            out['eef_position_l1_m'] = float(np.abs(p[..., :3] - g[..., :3]).mean())
            out['eef_quaternion_l1'] = float(np.abs(p[..., 3:] - g[..., 3:]).mean())
        out[f'{field}_l1'] = float(np.abs(p - g).mean())
    out['l1'] = float(np.mean([out[f'{f}_l1'] for f in FIELDS]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', default=os.environ.get('KAIROS_PRETRAINED',
                                                           'checkpoints/Kairos3.2-WAM-14B-Base/model.safetensors'))
    ap.add_argument('--output', default=str(HERE / 'output'))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    data = np.load(HERE / 'input/windows.npz')
    prompts = json.loads((HERE / 'input/prompts.json').read_text())
    n = len(prompts)

    os.environ['KAIROS_PRETRAINED'] = a.checkpoint   # config.py reads the model switches from this file
    t0 = time.time()
    policy = KairosPolicy(str(HERE / 'config.py'), a.checkpoint)
    load_s = time.time() - t0
    pred = {f: [] for f in FIELDS}
    t1 = time.time()
    for i in range(n):
        out = policy.predict(images={'observation.images.image': data['image'][i],
                                     'observation.images.wrist_image': data['wrist_image'][i]},
                             state={'observation.eef_pose': data['eef_pose'][i],
                                    'observation.gripper_open': data['gripper_open'][i]},
                             prompt=prompts[i], seed=a.seed)
        for f in FIELDS:
            pred[f].append(out['fields'][f])
        print(f'window {i + 1:2d}/{n}  {prompts[i][:60]}', flush=True)
    pred = {f: np.stack(v).astype(np.float32) for f, v in pred.items()}
    result = dict(windows=n, horizon=int(pred['eef_pose.left'].shape[1]), seed=a.seed,
                  checkpoint=Path(a.checkpoint).name, load_seconds=round(load_s, 1),
                  predict_seconds_per_window=round((time.time() - t1) / n, 3),
                  error_vs_recorded_actions=metrics(pred, data))

    out_dir = Path(a.output); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / 'predictions.npz', **pred)
    (out_dir / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
