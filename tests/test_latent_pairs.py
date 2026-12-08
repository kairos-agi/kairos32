# SPDX-License-Identifier: Apache-2.0
"""CPU test of the latent frame-pair schedule and of the window <-> latent row pairing."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.latent.cdlam import pair_of_row, uses_stride2  # noqa: E402
from kairos.latent.pairs import latent_tokens  # noqa: E402


def test_pair_schedule():
    assert not uses_stride2(30) and not uses_stride2(40) and uses_stride2(47.95) and uses_stride2(60)
    k = 9
    assert [pair_of_row(i, k, False) for i in range(4)] == [(0, 0), (0, 1), (1, 2), (2, 3)]
    s2 = [pair_of_row(i, k, True) for i in range(k)]
    assert s2[:5] == [(0, 0), (0, 2), (0, 2), (2, 4), (2, 4)]
    assert s2[-1] == (6, 8) and pair_of_row(9, 10, True) == (8, 9)   # even K: last row falls back to (K-2, K-1)


def test_window_pairing():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        lat = rng.normal(size=(50, 32)).astype(np.float32)
        np.save(f'{d}/ep.npy', lat)
        Path(f'{d}/stats.json').write_text(json.dumps(dict(q01=[-3.0] * 32, q99=[3.0] * 32)))
        out = latent_tokens(f'{d}/ep.npy', f'{d}/stats.json', start=10, horizon=8, stride=1)
        assert out['co_latent_mask'].all() and bool(out['co_latent_valid'])
        np.testing.assert_allclose(out['co_latent_action'].numpy(), np.clip(lat[11:19] / 3.0, -1, 1), atol=1e-6)
        tail = latent_tokens(f'{d}/ep.npy', f'{d}/stats.json', start=45, horizon=8, stride=1)
        assert tail['co_latent_mask'][:, 0].tolist() == [True] * 4 + [False] * 4      # rows 46..49 exist
        s2 = latent_tokens(f'{d}/ep.npy', f'{d}/stats.json', start=0, horizon=6, stride=2)
        assert s2['co_latent_mask'][:, 0].tolist() == [False, True, False, True, False, True]   # frames 1..6: even only
        none = latent_tokens(f'{d}/missing.npy', f'{d}/stats.json', start=0, horizon=4)
        assert not bool(none['co_latent_valid']) and not none['co_latent_mask'].any()


if __name__ == '__main__':
    test_pair_schedule()
    test_window_pairing()
    print('ok')
