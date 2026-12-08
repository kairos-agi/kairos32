# SPDX-License-Identifier: Apache-2.0
"""CPU test: every example embodiment in configs/posttrain/examples encodes synthetic recordings of its documented
layout into UAS-256 and decodes the actions back without loss (python tests/test_examples.py)."""
import glob
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kairos.datasets.lerobot_posttrain_dataset import check_embodiments, encode_window, select_embodiment  # noqa: E402
from kairos.datasets.uas_wholebody.stats import compute_q1_q99, normalize_q1_q99  # noqa: E402
from kairos.inference.policy import KairosPolicy  # noqa: E402


def load_embodiment(path):
    """EMBODIMENT of an example config, without running its model / checkpoint part."""
    src = open(path).read()
    src = src[:src.index('# Co-denoising with CD-LAM')]
    scope = {}
    exec(compile(src, path, 'exec'), scope)
    return scope['EMBODIMENT']


def synthetic(emb, n, rng):
    widths = {}
    for spec in (emb['state'], emb['action']):
        for column, idx in spec.values():
            widths[column] = max(widths.get(column, 0), max(idx) + 1)
    cols = {c: np.cumsum(rng.normal(scale=0.01, size=(n, w)), 0).astype(np.float32) for c, w in widths.items()}
    g = emb['gripper']
    for spec in (emb['state'], emb['action']):
        for name, (column, idx) in spec.items():
            if name.startswith('gripper'):
                cols[column][:, idx[0]] = rng.uniform(min(g['closed'], g['open']), max(g['closed'], g['open']), n)
            if name.startswith('eef_pose'):
                q = rng.normal(size=(n, 4))
                q /= np.linalg.norm(q, axis=1, keepdims=True)
                order = [3, 4, 5, 6] if emb['quaternion_order'] == 'xyzw' else [4, 5, 6, 3]
                for k, j in enumerate(order):
                    cols[column][:, idx[j]] = q[:, k]
    return cols


def roundtrip(emb_all, H=32):
    rng = np.random.default_rng(0)
    embs = check_embodiments(emb_all)
    worst = {}
    for width, emb in embs.items():
        cols = synthetic(emb, 160, rng)
        assert select_embodiment(embs, {c: v[0] for c, v in cols.items()}) is emb
        windows = []
        for s in range(0, 160 - H, 9):
            sid = np.arange(s, s + H)
            rows = lambda ids: [{c: cols[c][i] for c in cols} for i in ids]
            windows.append((s, encode_window(rows(sid), rows(sid + 1), emb)))
        stats = dict(state=compute_q1_q99(np.stack([w.states for _, w in windows]), np.stack([w.states_mask for _, w in windows])),
                     action=compute_q1_q99(np.stack([w.actions for _, w in windows]), np.stack([w.actions_mask for _, w in windows])))
        for k in ('state', 'action'):   # widen the bounds so nothing is clipped
            stats[k]['q1'] = (np.asarray(stats[k]['q1']) - 1.0).tolist()
            stats[k]['q99'] = (np.asarray(stats[k]['q99']) + 1.0).tolist()
        pol = KairosPolicy.__new__(KairosPolicy)
        pol.embs, pol.emb, pol.stats, pol.horizon = embs, emb, stats, H
        for s, w in windows:
            norm = normalize_q1_q99(w.actions, stats['action'], w.actions_mask)
            state_col = next(iter(emb['state'].values()))[0]
            _, _, _, anchor = pol._encode_state({c: cols[c][s] for c in cols})
            fields = pol.decode(norm, w.actions_mask[0], anchor)
            for name, (column, idx) in emb['action'].items():
                gt, pred = cols[column][s + 1: s + 1 + H][:, idx], fields[name]
                if name.startswith('eef_pose'):
                    sign = np.sign(np.sum(pred[:, 3:] * gt[:, 3:], 1, keepdims=True))
                    pred = np.concatenate([pred[:, :3], pred[:, 3:] * sign], 1)
                worst[f'{width}:{name}'] = max(worst.get(f'{width}:{name}', 0.0), float(np.abs(pred - gt).max()))
    return worst


def test_examples():
    files = sorted(glob.glob(str(ROOT / 'configs/posttrain/examples/*.py')))
    assert files
    for f in files:
        worst = roundtrip(load_embodiment(f))
        assert max(worst.values()) < 1e-4, (os.path.basename(f), worst)


if __name__ == '__main__':
    for f in sorted(glob.glob(str(ROOT / 'configs/posttrain/examples/*.py'))):
        worst = roundtrip(load_embodiment(f))
        print(f'{os.path.basename(f):32s} fields {len(worst):2d}  max abs error {max(worst.values()):.2e}')
