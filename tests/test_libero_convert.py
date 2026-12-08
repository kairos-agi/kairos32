# SPDX-License-Identifier: Apache-2.0
"""CPU test: tools/convert_libero.py + the LIBERO example embodiment reproduce the reference LIBERO targets below
(python tests/test_libero_convert.py).

Reference targets, for a window starting at frame t with state rows s[t..t+H-1] and the
OSC commands a[t..t+H-1] issued at those rows:
    state     : p[t], rot6d(R[t]), gripper = |finger1[t]| / 0.04
    action[k] : (p[t+k] + 0.05 * a_xyz[t+k]) - p[t],
                rot6d(Exp(0.5 * a_rotvec[t+k]) @ R[t+k] @ R[t]^T),
                openness of the gripper command a_g[t+k]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from convert_libero import convert_episode, detect_gripper_contract  # noqa: E402
from kairos.datasets.lerobot_posttrain_dataset import check_embodiments, encode_window  # noqa: E402

H = 36


def rot6d(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def reference(s, a, t, contract):
    R = Rotation.from_rotvec(s[:, 3:6]).as_matrix()
    d = np.clip(a[:, :6], -1, 1) * np.array([.05, .05, .05, .5, .5, .5])
    sid = np.arange(t, t + H)
    state = np.zeros(256)
    state[14:17], state[17:23], state[32] = s[t, :3], rot6d(R[t]), np.clip(abs(s[t, 6]) / .04, 0, 1)
    act = np.zeros((H, 256))
    act[:, 14:17] = s[sid, :3] + d[sid, :3] - s[t, :3]
    act[:, 17:23] = rot6d(Rotation.from_rotvec(d[sid, 3:6]).as_matrix() @ R[sid] @ R[t].T)
    g = a[sid, 6] if contract == 'signed' else 1 - 2 * a[sid, 6]
    act[:, 32] = np.clip((1 - g) / 2, 0, 1)
    return state, act


def synthetic_episode(n, contract, rng):
    p = np.cumsum(rng.normal(scale=.01, size=(n, 3)), 0) + [0, 0, .8]
    rv = Rotation.from_euler('xyz', np.cumsum(rng.normal(scale=.03, size=(n, 3)), 0) + [np.pi, 0, 0]).as_rotvec()
    fingers = rng.uniform(0, .04, size=(n, 1))
    s = np.concatenate([p, rv, fingers, -fingers], 1).astype(np.float32)
    a = rng.uniform(-1.2, 1.2, size=(n, 7)).astype(np.float32)          # includes values beyond the OSC clip
    a[:, 6] = rng.choice([-1.0, 1.0], n) if contract == 'signed' else rng.choice([0.0, 1.0], n)
    return s, a


def libero_embodiment():
    src = (ROOT / 'configs/posttrain/examples/libero.py').read_text()
    scope = {}
    exec(compile(src[:src.index('# Co-denoising with CD-LAM')], 'libero.py', 'exec'), scope)
    return next(iter(check_embodiments(scope['EMBODIMENT']).values()))


def test_libero_convert():
    rng = np.random.default_rng(0)
    emb = libero_embodiment()
    for contract in ('open01', 'signed'):
        s, a = synthetic_episode(120, contract, rng)
        if contract == 'signed':
            a[0, 6] = -1.0
        assert detect_gripper_contract(a) == contract
        cols = convert_episode(s, a, contract)
        assert all(np.all(q[:, 6] >= 0) for q in (cols['observation.eef_pose'], cols['action.eef_target']))
        rows = lambda ids: [{c: v[i] for c, v in cols.items()} for i in ids]
        worst = 0.0
        for t in range(0, len(s) - H, 7):
            sid = np.arange(t, t + H)
            w = encode_window(rows(sid), rows(sid + 1), emb)
            ref_s, ref_a = reference(s, a, t, contract)
            active = np.r_[14:23, 32]
            assert np.array_equal(np.flatnonzero(w.states_mask[0]), active)
            assert np.array_equal(np.flatnonzero(w.actions_mask[0]), active)
            worst = max(worst, np.abs(w.states[0][active] - ref_s[active]).max(),
                        np.abs(w.actions[:, active] - ref_a[:, active]).max())
        assert worst < 1e-5, (contract, worst)


if __name__ == '__main__':
    test_libero_convert()
    print('LIBERO conversion matches the reference targets')
