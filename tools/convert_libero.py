# SPDX-License-Identifier: Apache-2.0
"""Convert a LIBERO / LIBERO-Plus LeRobot dataset into absolute end-effector targets for Kairos post-training.

    python tools/convert_libero.py --src data/libero_10_no_noops_1.0.0_lerobot --dst data/libero_10_kairos

LIBERO records the robosuite OSC_POSE *command* of every step: a normalized position / rotation-vector
increment in [-1, 1] and a gripper command. Kairos learns absolute end-effector targets (relative to the
chunk start, see docs/DATA.md), so this tool rebuilds, for every frame j >= 1, the pose that the command of
frame j-1 asked the controller to reach:

    p_target[j] = p[j-1] + 0.05 * clip(cmd_xyz[j-1])                      (metres)
    R_target[j] = Exp(0.5 * clip(cmd_rotvec[j-1])) @ R[j-1]               (radians)

with the default LIBERO controller output limits (0.05 m, 0.5 rad). The new columns (the original ones are
kept):

    observation.eef_pose     [x, y, z, qx, qy, qz, qw]   measured pose at frame j (robot base frame)
    observation.gripper_open [openness]                  first finger joint / 0.04 m, 0 closed .. 1 open
    action.eef_target        [x, y, z, qx, qy, qz, qw]   commanded target pose for frame j (from frame j-1)
    action.gripper_open      [openness]                  gripper command issued at frame j-1, 0 closed .. 1 open

Row 0 has no previous command; it holds the measured pose and the first command (it is never used as a
training target, because targets start one frame after the observation).

Gripper commands: the published LIBERO LeRobot sets (``*_no_noops_1.0.0_lerobot``) store 1 = open,
0 = close; LIBERO-Plus and raw robosuite store -1 = open, +1 = close. ``--gripper-action auto`` tells them
apart from the values. Videos are symlinked (``--copy-videos`` to copy them).

Every video is then decoded once, the way the training dataset reads it (decord, else PyAV). Episodes with a
video that cannot be decoded are left out of ``meta/episodes.jsonl`` and listed in
``meta/kairos_excluded_episodes.json`` (``--skip-video-check`` turns this off). In the published sets this
drops one episode: libero_goal episode 82, whose wrist video is corrupt at the source.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

OSC_OUTPUT_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5], np.float32)
FINGER_OPEN_M = 0.04
NEW_FEATURES = {
    'observation.eef_pose': ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'],
    'observation.gripper_open': ['openness'],
    'action.eef_target': ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'],
    'action.gripper_open': ['openness'],
}


def gripper_command_openness(cmd: np.ndarray, contract: str) -> np.ndarray:
    """Gripper command -> openness (0 closed, 1 open)."""
    cmd = np.asarray(cmd, np.float32)
    if contract == 'open01':          # published LeRobot sets: 1 = open, 0 = close
        if np.any(cmd < 0) or np.any(cmd > 1):
            raise ValueError('open01 gripper commands must lie in [0, 1]')
        signed = 1.0 - 2.0 * cmd
    elif contract == 'signed':        # robosuite / LIBERO-Plus: -1 = open, +1 = close
        if np.any(np.abs(cmd) > 1):
            raise ValueError('signed gripper commands must lie in [-1, 1]')
        signed = cmd
    else:
        raise ValueError(f'unknown gripper contract {contract!r}')
    return np.clip((1.0 - signed) / 2.0, 0.0, 1.0).astype(np.float32)


def detect_gripper_contract(actions: np.ndarray) -> str:
    g = np.asarray(actions)[:, 6]
    return 'signed' if np.any(g < -1e-6) else 'open01'


def convert_episode(states: np.ndarray, actions: np.ndarray, contract: str) -> dict:
    """states [T, 8] = (xyz, rotvec, finger1, finger2), actions [T, 7] = (OSC xyz, OSC rotvec, gripper)."""
    s = np.asarray(states, np.float32)
    a = np.asarray(actions, np.float32)
    if s.ndim != 2 or s.shape[1] != 8 or a.shape != (len(s), 7) or len(s) < 2:
        raise ValueError(f'expected LIBERO state [T,8] and action [T,7], got {s.shape} {a.shape}')
    if not (np.isfinite(s).all() and np.isfinite(a).all()):
        raise ValueError('non-finite LIBERO values')
    R = Rotation.from_rotvec(s[:, 3:6]).as_matrix()
    delta = np.clip(a[:, :6], -1.0, 1.0) * OSC_OUTPUT_SCALE
    target_p = np.empty_like(s[:, :3])
    target_R = np.empty_like(R)
    target_p[0], target_R[0] = s[0, :3], R[0]
    target_p[1:] = s[:-1, :3] + delta[:-1, :3]
    target_R[1:] = Rotation.from_rotvec(delta[:-1, 3:6]).as_matrix() @ R[:-1]
    command_open = gripper_command_openness(a[:, 6], contract)
    target_open = np.empty_like(command_open)
    target_open[0], target_open[1:] = command_open[0], command_open[:-1]
    def quat(m):   # xyzw with w >= 0, so each orientation has one representation
        q = Rotation.from_matrix(m).as_quat()
        return (q * np.where(q[:, 3:4] < 0, -1.0, 1.0)).astype(np.float32)
    return {
        'observation.eef_pose': np.concatenate([s[:, :3], quat(R)], 1).astype(np.float32),
        'observation.gripper_open': np.clip(np.abs(s[:, 6:7]) / FINGER_OPEN_M, 0.0, 1.0).astype(np.float32),
        'action.eef_target': np.concatenate([target_p, quat(target_R)], 1).astype(np.float32),
        'action.gripper_open': target_open[:, None],
    }


def _decode_error(path: str):
    """None if the video decodes the way the training dataset reads it, else the error message."""
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(path, ctx=cpu(0), num_threads=1)
        vr.get_batch(list(range(len(vr)))).asnumpy()
        return None
    except Exception:   # decord missing or codec unsupported (e.g. AV1): the dataset falls back to PyAV
        pass
    try:
        import av
        with av.open(path) as c:
            n = sum(1 for _ in c.decode(video=0))
        return None if n else 'no frames'
    except Exception as exc:  # noqa: BLE001
        return f'{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ""}'


def _check_episode(job):
    i, paths = job
    errors = {p: e for p in paths for e in [_decode_error(p)] if e}
    return i, errors


def _list_column(values: np.ndarray) -> pa.Array:
    return pa.array(values.tolist(), type=pa.list_(pa.float32()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True, help='LIBERO LeRobot v2.x dataset root')
    p.add_argument('--dst', required=True, help='output dataset root (created)')
    p.add_argument('--gripper-action', choices=['auto', 'open01', 'signed'], default='auto')
    p.add_argument('--copy-videos', action='store_true', help='copy videos instead of symlinking them')
    p.add_argument('--skip-video-check', action='store_true', help='do not decode the videos to find broken episodes')
    p.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1), help='processes for the video check')
    a = p.parse_args()

    src, dst = Path(a.src).resolve(), Path(a.dst)
    info = json.loads((src / 'meta/info.json').read_text())
    if not str(info.get('codebase_version', '')).startswith('v2'):
        raise SystemExit(f'expected a LeRobot v2.x dataset, got {info.get("codebase_version")}')
    if dst.exists():
        raise SystemExit(f'{dst} exists')
    episodes = [json.loads(l) for l in (src / 'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
    (dst / 'meta').mkdir(parents=True)
    for f in (src / 'meta').iterdir():
        if f.name != 'info.json':
            shutil.copy2(f, dst / 'meta' / f.name)

    contracts = set()
    for ep in episodes:
        i = int(ep['episode_index'])
        rel = info['data_path'].format(episode_chunk=i // info['chunks_size'], episode_index=i)
        table = pq.read_table(src / rel)
        states = np.asarray(table['observation.state'].to_pylist(), np.float32)
        actions = np.asarray(table['action'].to_pylist(), np.float32)
        contract = a.gripper_action if a.gripper_action != 'auto' else detect_gripper_contract(actions)
        contracts.add(contract)
        for name, values in convert_episode(states, actions, contract).items():
            table = table.append_column(name, _list_column(values))
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dst / rel)
    if a.gripper_action == 'auto' and len(contracts) > 1:
        raise SystemExit(f'episodes disagree on the gripper convention {contracts}; pass --gripper-action')

    for name, names in NEW_FEATURES.items():
        info['features'][name] = {'dtype': 'float32', 'shape': [len(names)], 'names': names}
    (dst / 'meta/info.json').write_text(json.dumps(info, indent=4))
    (dst / 'meta/kairos_conversion.json').write_text(json.dumps(dict(
        tool='tools/convert_libero.py', source=str(src), gripper_action=sorted(contracts),
        osc_output_scale=OSC_OUTPUT_SCALE.tolist(), finger_open_m=FINGER_OPEN_M,
        target_definition='row j = pose commanded at row j-1; row 0 = measured pose'), indent=2))
    if (src / 'videos').exists():
        if a.copy_videos:
            shutil.copytree(src / 'videos', dst / 'videos')
        else:
            os.symlink(src / 'videos', dst / 'videos', target_is_directory=True)
    excluded = {}
    if not a.skip_video_check and info.get('video_path'):
        from multiprocessing import Pool
        keys = [k for k, v in info['features'].items() if v.get('dtype') == 'video']
        jobs = []
        for ep in episodes:
            i = int(ep['episode_index'])
            jobs.append((i, [str(src / info['video_path'].format(episode_chunk=i // info['chunks_size'], episode_index=i,
                                                                    video_key=k)) for k in keys]))
        with Pool(max(1, a.workers)) as pool:
            for i, errors in pool.imap_unordered(_check_episode, jobs, chunksize=4):
                if errors:
                    excluded[i] = {os.path.relpath(k, src): v for k, v in errors.items()}
        if excluded:
            kept = [ep for ep in episodes if int(ep['episode_index']) not in excluded]
            (dst / 'meta/episodes.jsonl').write_text(''.join(json.dumps(ep) + '\n' for ep in kept))
            (dst / 'meta/kairos_excluded_episodes.json').write_text(json.dumps(dict(
                reason='video cannot be decoded; episode left out of meta/episodes.jsonl (its parquet is kept)',
                episodes={str(k): v for k, v in sorted(excluded.items())}), indent=2))
            for i, errors in sorted(excluded.items()):
                print(f'excluded episode {i}: {errors}')
    print(f'{len(episodes) - len(excluded)} episodes -> {dst} ({len(excluded)} excluded for broken videos; '
          f'gripper commands: {", ".join(sorted(contracts))})')


if __name__ == '__main__':
    main()
