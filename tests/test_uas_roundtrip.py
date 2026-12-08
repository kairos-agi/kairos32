# SPDX-License-Identifier: Apache-2.0
"""CPU test: native actions -> UAS-256 (as in training) -> back to native (as in inference) is lossless.

Covers absolute joints, gripper openness, dexterous hands and the relative slots (end-effector pose,
waist, head) in both arm-control modes. Run: python -m pytest tests/ (or python tests/test_uas_roundtrip.py).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.datasets.lerobot_posttrain_dataset import _check_embodiment, encode_window  # noqa: E402
from kairos.datasets.uas_wholebody.stats import compute_q1_q99, normalize_q1_q99  # noqa: E402
from kairos.inference.policy import KairosPolicy  # noqa: E402


def _random_quat(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _episode(rng, n, mode):
    """state / action columns of a synthetic bimanual robot with hands, waist and head."""
    cols = {}
    for name in ('observation.state', 'action'):
        joints = np.cumsum(rng.normal(scale=0.02, size=(n, 14)), 0)
        grip = rng.uniform(0.0, 0.08, size=(n, 2))
        hands = rng.uniform(-1, 1, size=(n, 12))
        pos = np.cumsum(rng.normal(scale=0.005, size=(n, 6)), 0) + 0.4
        quat = np.concatenate([_random_quat(rng, n), _random_quat(rng, n)], 1)
        waist = np.cumsum(rng.normal(scale=0.01, size=(n, 3)), 0)
        head = np.cumsum(rng.normal(scale=0.01, size=(n, 2)), 0)
        cols[name] = np.concatenate([joints, grip, hands, pos[:, :3], quat[:, :4], pos[:, 3:], quat[:, 4:],
                                     waist, head], 1).astype(np.float32)
    return cols


def _embodiment(mode):
    m = {}
    if mode == 'joint':
        m.update({'arm_joint.left': list(range(0, 7)), 'arm_joint.right': list(range(7, 14))})
    else:
        m.update({'eef_pose.left': list(range(28, 35)), 'eef_pose.right': list(range(35, 42))})
    m.update({'gripper.left': [14], 'gripper.right': [15],
              'dex_hand_joint.left': list(range(16, 22)), 'dex_hand_joint.right': list(range(22, 28)),
              'waist': [42, 43, 44], 'head': [45, 46]})
    return _check_embodiment(dict(
        cameras=['cam'], arm_control_mode=mode, gripper=dict(closed=0.0, open=0.08),
        state={k: ('observation.state', v) for k, v in m.items()},
        action={k: ('action', v) for k, v in m.items()}))


def _roundtrip(mode, seed=0, H=32):
    rng = np.random.default_rng(seed)
    emb = _embodiment(mode)
    cols = _episode(rng, 200, mode)
    windows = []
    for s in range(0, 200 - H, 7):
        sid = np.arange(s, s + H)
        rows = lambda ids: [{c: cols[c][i] for c in cols} for i in ids]
        windows.append((s, encode_window(rows(sid), rows(sid + 1), emb)))
    b = [w for _, w in windows]
    stats = dict(state=compute_q1_q99(np.stack([x.states for x in b]), np.stack([x.states_mask for x in b])),
                 action=compute_q1_q99(np.stack([x.actions for x in b]), np.stack([x.actions_mask for x in b])))
    # stats are computed on the same windows, so no value is clipped by normalization
    for k in ('state', 'action'):
        stats[k]['q1'] = (np.asarray(stats[k]['q1']) - 1.0).tolist()
        stats[k]['q99'] = (np.asarray(stats[k]['q99']) + 1.0).tolist()
    policy = KairosPolicy.__new__(KairosPolicy)          # decoding only, no model
    policy.emb, policy.embs, policy.stats, policy.horizon = emb, {None: emb}, stats, H
    worst = {}
    for s, w in windows:
        norm = normalize_q1_q99(w.actions, stats['action'], w.actions_mask)
        _, _, _, anchor_raw = policy._encode_state({'observation.state': cols['observation.state'][s]})
        fields = policy.decode(norm, w.actions_mask[0], anchor_raw)
        for name, (column, idx) in emb['action'].items():
            gt = cols[column][s + 1: s + 1 + H][:, idx]
            pred = fields[name]
            if name.startswith('eef_pose'):   # q and -q are the same rotation
                sign = np.sign(np.sum(pred[:, 3:] * gt[:, 3:], 1, keepdims=True))
                pred = np.concatenate([pred[:, :3], pred[:, 3:] * sign], 1)
            worst[name] = max(worst.get(name, 0.0), float(np.abs(pred - gt).max()))
    return worst


def test_joint_mode():
    worst = _roundtrip('joint')
    assert max(worst.values()) < 1e-4, worst


def test_eef_mode():
    worst = _roundtrip('eef')
    assert max(worst.values()) < 1e-4, worst


if __name__ == '__main__':
    for mode in ('joint', 'eef'):
        print(mode, _roundtrip(mode))
