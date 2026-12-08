# SPDX-License-Identifier: Apache-2.0
"""q01/q99 normalization stats of extracted CD-LAM latents (one file per dataset / camera).

    python tools/compute_latent_stats.py --latents data/my_dataset/kairos_latents \
        --output data/my_dataset/kairos_latents/latent_action_qstats.json

Several directories (e.g. the four LIBERO suites trained together) give one shared file; they must come from the
same CD-LAM checkpoint and stride.

Same recipe as the per-source stats of Kairos pre-training: up to 5000 episodes (seed 42); rows
``a[stride::stride]`` of each file (no first-frame row; even rows only for stride-2 files); at most
1000 evenly spaced tokens per episode and 5M tokens in total; then per-dimension 1% / 99% quantiles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--latents', required=True, nargs='+', help='directory (or directories) written by tools/extract_latents.py')
    p.add_argument('--output', required=True)
    p.add_argument('--episodes', type=int, default=5000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cap', type=int, default=1000, help='max tokens per episode')
    p.add_argument('--max-tokens', type=int, default=5_000_000)
    a = p.parse_args()

    roots = [Path(x) for x in a.latents]
    manifests = [json.loads((r / 'manifest.json').read_text()) for r in roots]
    manifest = manifests[0]
    stride = int(manifest.get('stride', 1))
    for r, m in zip(roots, manifests):
        if int(m.get('stride', 1)) != stride or m.get('model') != manifest.get('model'):
            raise SystemExit(f'{r}: stride / model differ from {roots[0]}')
    files = [f for r in roots for f in sorted(r.glob('episode_*.npy'))]
    if not files:
        raise SystemExit(f'no episode_*.npy in {", ".join(map(str, roots))}')
    picked = random.Random(a.seed).sample(files, min(a.episodes, len(files)))
    tokens, total = [], 0
    for f in picked:
        arr = np.load(f)[stride::stride]
        if len(arr) > a.cap:
            arr = arr[np.linspace(0, len(arr) - 1, a.cap).round().astype(int)]
        arr = arr[np.isfinite(arr).all(axis=1)]
        if total + len(arr) > a.max_tokens:
            arr = arr[:max(0, a.max_tokens - total)]
        if len(arr):
            tokens.append(arr.astype(np.float64))
            total += len(arr)
    data = np.concatenate(tokens)
    out = dict(q01=np.quantile(data, 0.01, axis=0).tolist(), q99=np.quantile(data, 0.99, axis=0).tolist(),
               dim=int(data.shape[1]), count_episodes_sampled=len(picked), count_tokens=int(len(data)),
               seed=a.seed, stride=stride, token_budget=dict(applied_per_episode_cap=a.cap, max_total_tokens=a.max_tokens),
               sample_hash=hashlib.sha256('\n'.join((f.name if len(roots) == 1 else f'{f.parent.parent.name}/{f.name}')
                                                     for f in picked).encode()).hexdigest(),
               model=manifest.get('model'), camera=manifest.get('camera'))
    Path(a.output).write_text(json.dumps(out, indent=1))
    print(f'{len(picked)} episodes, {len(data)} tokens -> {a.output}')


if __name__ == '__main__':
    main()
