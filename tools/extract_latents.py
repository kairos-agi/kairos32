# SPDX-License-Identifier: Apache-2.0
"""Extract CD-LAM latent actions for every episode of a LeRobot v2.x dataset (for co-denoise post-training).

    python tools/extract_latents.py --root data/my_dataset --camera observation.images.top \
        --cdlam-ckpt checkpoints/CD-LAM/models/lam/model.pt --out data/my_dataset/kairos_latents

Writes ``<out>/episode_XXXXXX.npy`` (float32 ``[K, 32]``, one row per video frame, see
``kairos/latent/cdlam.py``) and ``<out>/manifest.json``. Use the main (head / third-person) camera,
not a wrist camera: this is what the latents were computed on in pre-training. Already extracted
episodes are skipped, so the command can be re-run after an interruption. Shard the work over GPUs
with ``--num-shards N --shard-index i`` (one process per GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.datasets.lerobot_posttrain_dataset import LeRobotEpisodeReader  # noqa: E402
from kairos.latent import cdlam  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True, help='LeRobot v2.x dataset root')
    p.add_argument('--camera', required=True, help='video key of the main camera')
    p.add_argument('--cdlam-ckpt', required=True, help=f'{cdlam.CKPT_RELPATH} of {cdlam.HF_REPO}@{cdlam.HF_REVISION}')
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', default='', help='subset, e.g. "0-99"; default all')
    p.add_argument('--batch-size', type=int, default=32, help='frame pairs per forward (lower it on OOM)')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--no-verify', action='store_true', help='skip the checkpoint sha256 check')
    a = p.parse_args()

    os.environ.setdefault('LAM_ATTENTION_BACKEND', 'sdpa')
    reader = LeRobotEpisodeReader(a.root)
    wanted = None
    if a.episodes:
        wanted = set()
        for part in a.episodes.split(','):
            lo, _, hi = part.partition('-')
            wanted.update(range(int(lo), int(hi or lo) + 1))
    episodes = [int(e['episode_index']) for e in reader.episodes if wanted is None or int(e['episode_index']) in wanted]
    episodes = episodes[a.shard_index::a.num_shards]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = cdlam.load_cdlam(a.cdlam_ckpt, a.device, verify=not a.no_verify)
    print(f'CD-LAM loaded; {len(episodes)} episodes in this shard', flush=True)
    done, t0 = 0, time.time()
    for idx in episodes:
        target = out / f'episode_{idx:06d}.npy'
        if target.exists():
            continue
        video = reader.video_path(idx, a.camera)
        fps = cdlam.video_fps(str(video))
        if not np.isfinite(fps):
            fps = reader.fps
        z = cdlam.extract_video_latents(model, cdlam.iter_video_frames(str(video)), fps, a.batch_size, a.device)
        tmp = target.with_suffix(f'.{os.getpid()}.tmp.npy')
        np.save(tmp, z)
        os.replace(tmp, target)
        done += 1
        print(f'episode {idx}: {z.shape[0]} rows, fps {fps:.3f}, stride {2 if cdlam.uses_stride2(fps) else 1} '
              f'({done}/{len(episodes)}, {time.time() - t0:.0f}s)', flush=True)
    if a.shard_index == 0:
        manifest = dict(camera=a.camera, model=f'{cdlam.HF_REPO}@{cdlam.HF_REVISION}/{cdlam.CKPT_RELPATH}',
                        sha256=cdlam.CKPT_SHA256, latent_dim=cdlam.LATENT_DIM, dataset_fps=reader.fps,
                        stride=2 if cdlam.uses_stride2(reader.fps) else 1,
                        layout='row i = latent of frame i; row 0 repeats frame 0 (no motion)')
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
