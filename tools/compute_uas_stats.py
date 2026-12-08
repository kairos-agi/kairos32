# SPDX-License-Identifier: Apache-2.0
"""Compute the q01/q99 UAS-256 normalization stats of one embodiment from a LeRobot dataset.

    python tools/compute_uas_stats.py --config configs/posttrain/example_lerobot.py --output stats.json

The config is the post-training config: its ``data['train']`` (root, embodiment, horizon) is
used, so the stats see exactly the windows training will see. Actions are encoded the same way
as in training (relative slots are relative to the window's first state), so action stats must
be recomputed whenever the horizon or arm_control_mode changes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.datasets.lerobot_posttrain_dataset import (  # noqa: E402
    LeRobotEpisodeReader, _read_columns, check_embodiments, encode_window, select_embodiment)
from kairos.datasets.uas_wholebody.schema import UAS_VERSION  # noqa: E402
from kairos.datasets.uas_wholebody.stats import STATS_VERSION, compute_q1_q99  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='post-training config (python file)')
    p.add_argument('--output', required=True)
    p.add_argument('--windows-per-episode', type=int, default=64,
                   help='windows sampled per episode (evenly spaced); 0 = every window')
    p.add_argument('--max-episodes', type=int, default=0)
    a = p.parse_args()

    from mmengine.config import Config
    cfg = Config.fromfile(a.config, lazy_import=False)   # also works in venv / uv environments
    train = dict(cfg.data['train'])
    embs = check_embodiments(train['embodiment'])
    emb = next(iter(embs.values()))
    horizon = int(train.get('action_horizon', 32))
    columns = tuple(sorted({c for e in embs.values() for spec in (e['state'], e['action']) for c, _ in spec.values()}))
    roots = train['root'] if isinstance(train['root'], (list, tuple)) else [train['root']]
    wanted = None if train.get('episodes') is None else {int(e) for e in train['episodes']}

    states, smasks, actions, amasks, used = [], [], [], [], 0
    for root in roots:
        reader = LeRobotEpisodeReader(root)
        for ep in reader.episodes:
            idx = int(ep['episode_index'])
            if wanted is not None and idx not in wanted:
                continue
            if a.max_episodes and used >= a.max_episodes:
                break
            n = int(ep['length'])
            if n <= horizon:
                continue
            cols = _read_columns(str(reader.parquet_path(idx)), columns)
            starts = np.arange(n - horizon)
            if a.windows_per_episode and len(starts) > a.windows_per_episode:
                starts = np.unique(np.linspace(0, len(starts) - 1, a.windows_per_episode).round().astype(int))
            variant = select_embodiment(embs, {c: cols[c][0] for c in columns})
            for s in starts:
                sid = np.arange(s, s + horizon)
                b = encode_window([{c: cols[c][i] for c in columns} for i in sid],
                                  [{c: cols[c][i + 1] for c in columns} for i in sid], variant)
                states.append(b.states); smasks.append(b.states_mask)
                actions.append(b.actions); amasks.append(b.actions_mask)
            used += 1
    if not states:
        raise SystemExit('no usable window found')
    out = dict(
        version=STATS_VERSION, uas_version=UAS_VERSION,
        dataset_name=str(train.get('dataset_name') or Path(roots[0]).name),
        embodiment_id=str(emb.get('name', 'custom')),
        arm_control_mode=emb['arm_control_mode'],
        state=compute_q1_q99(np.stack(states), np.stack(smasks)),
        action=compute_q1_q99(np.stack(actions), np.stack(amasks)),
        metadata=dict(episodes=used, windows=len(states), action_horizon=horizon,
                      roots=[Path(r).name for r in roots]),
    )
    Path(a.output).write_text(json.dumps(out))
    active = [i for i, v in enumerate(out['action']['valid']) if v]
    print(f'{used} episodes, {len(states)} windows; active action dims: {active}')


if __name__ == '__main__':
    main()
