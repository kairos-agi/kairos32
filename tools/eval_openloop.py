# SPDX-License-Identifier: Apache-2.0
"""Open-loop evaluation on held-out LeRobot episodes: predicted action chunk vs. recorded actions.

    python tools/eval_openloop.py --config configs/posttrain/my_robot.py \
        --checkpoint work/my_robot/step-15000-ema.safetensors --episodes 180-199 --output eval.json

For every window (start frame every ``--stride`` frames) the policy sees the frame and state at t and
predicts t+1 .. t+H; the score is the mean absolute error against the recorded action rows, per
embodiment field and overall, in the native units of your dataset. This is a cheap way to compare
checkpoints and recipes; it is not a substitute for closed-loop evaluation on the robot.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.datasets.lerobot_posttrain_dataset import LeRobotEpisodeReader, _open_video, _read_columns  # noqa: E402
from kairos.inference.policy import KairosPolicy  # noqa: E402


def parse_episodes(text):
    out = set()
    for part in str(text).split(','):
        if '-' in part:
            a, b = part.split('-')
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--root', default=None, help='dataset root (default: the config roots)')
    p.add_argument('--episodes', required=True, help='held-out episode indices, e.g. "180-199" or "3,7,9"')
    p.add_argument('--stride', type=int, default=32)
    p.add_argument('--max-windows', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', required=True)
    a = p.parse_args()

    policy = KairosPolicy(a.config, a.checkpoint)
    emb, H = policy.emb, policy.horizon
    roots = [a.root] if a.root else policy.config['data']['train']['root']
    roots = roots if isinstance(roots, (list, tuple)) else [roots]
    wanted = parse_episodes(a.episodes)
    columns = tuple(sorted({c for e in policy.embs.values() for spec in (e['state'], e['action']) for c, _ in spec.values()}))
    errors, n, t0 = defaultdict(list), 0, time.time()
    for root in roots:
        reader = LeRobotEpisodeReader(root)
        for ep in reader.episodes:
            idx = int(ep['episode_index'])
            if idx not in wanted or int(ep['length']) <= H:
                continue
            cols = _read_columns(str(reader.parquet_path(idx)), columns)
            videos = {k: _open_video(str(reader.video_path(idx, k))) for k in emb['cameras']}
            text = reader.episode_task(ep)
            for start in range(0, int(ep['length']) - H, a.stride):
                images = {k: v.get([start])[0] for k, v in videos.items()}
                state = {c: cols[c][start] for c in columns}
                out = policy.predict(images, state, text, seed=a.seed)
                for name, (column, idx_list) in policy.emb['action'].items():   # variant chosen for this state
                    gt = cols[column][start + 1: start + 1 + H][:, list(idx_list)]
                    pred = out['fields'][name]
                    if name.startswith('eef_pose'):   # q and -q are the same orientation
                        sign = np.sign(np.sum(pred[:, 3:] * gt[:, 3:], 1, keepdims=True))
                        pred = np.concatenate([pred[:, :3], pred[:, 3:] * np.where(sign == 0, 1, sign)], 1)
                    errors[name].append(float(np.abs(pred - gt).mean()))
                n += 1
                if a.max_windows and n >= a.max_windows:
                    break
            if a.max_windows and n >= a.max_windows:
                break
    if not n:
        raise SystemExit('no window evaluated (check --episodes and the horizon)')
    summary = dict(checkpoint=a.checkpoint, windows=n, horizon=H, stride=a.stride,
                   l1_per_field={k: float(np.mean(v)) for k, v in errors.items()},
                   l1=float(np.mean([np.mean(v) for v in errors.values()])),
                   seconds=round(time.time() - t0, 1), switches=policy.switches)
    Path(a.output).write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    main()
