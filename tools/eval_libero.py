# SPDX-License-Identifier: Apache-2.0
"""Closed-loop LIBERO evaluation of a post-trained checkpoint served by ``python -m kairos.agent.server``.

Two sub-commands:

    # client: runs inside a LIBERO simulator environment (LIBERO + robosuite + MuJoCo, EGL rendering)
    python tools/eval_libero.py run --url http://127.0.0.1:18000 \
        --jobs libero_10:0:0,libero_10:1:0 --output results/worker_0.jsonl
    # summary: any Python 3, reads the worker files
    python tools/eval_libero.py summarize results/

``tools/eval_libero.sh`` starts the servers and clients on one node and summarizes (docs/EXAMPLES.md, "LIBERO").

Protocol (the one behind the reference table in docs/EXAMPLES.md):
  * the official fixed initial state of every (task, episode); 50 episodes per task, 10 tasks per suite;
  * 10 no-op steps after reset; step limits 220 / 280 / 300 / 520 for spatial / object / goal / 10;
  * both 256 x 256 cameras rotated by 180 degrees, as in the published LeRobot sets; the state as written by
    tools/convert_libero.py (end-effector pose, quaternion with w >= 0, gripper openness);
  * the policy returns 36 absolute targets; the first ``--execute-steps`` (16) are run, each turned into an
    OSC_POSE command against the *current* state:
        xyz = clip((p_target - p) / 0.05, -1, 1),  rot = clip(rotvec(R_target R^T) / 0.5, -1, 1),
        gripper = 1 - 2 * openness   (robosuite: -1 open, +1 close)
    then the next chunk is requested; an episode succeeds as soon as the task's goal predicate holds.
One JSON line per episode; finished episodes are skipped when a client is restarted with the same output file.
"""
from __future__ import annotations

import argparse
import base64
import collections
import glob
import http.client
import io
import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
STEP_LIMITS = dict(libero_spatial=220, libero_object=280, libero_goal=300, libero_10=520)
NOOP_STEPS = 10
POS_SCALE, ROT_SCALE, FINGER_OPEN_M = 0.05, 0.5, 0.04     # LIBERO controller limits, as in tools/convert_libero.py
CAMERAS = {'observation.images.image': 'agentview_image', 'observation.images.wrist_image': 'robot0_eye_in_hand_image'}


def quat_xyzw_to_mat(q):
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def state_of(obs):
    q = np.asarray(obs['robot0_eef_quat'], np.float64)          # robosuite order: x, y, z, w
    q = q / np.linalg.norm(q)
    if q[3] < 0:
        q = -q                                                   # w >= 0, as tools/convert_libero.py writes it
    pose = np.concatenate([obs['robot0_eef_pos'], q]).astype(np.float32)
    grip = np.clip(abs(float(obs['robot0_gripper_qpos'][0])) / FINGER_OPEN_M, 0.0, 1.0)
    return {'observation.eef_pose': pose.tolist(), 'observation.gripper_open': [float(grip)]}


def png64(a):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a)).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def predict(url, obs, instruction, seed, retry_s):
    body = dict(instruction=instruction, seed=int(seed), state=state_of(obs),
                images={k: png64(obs[v][::-1, ::-1]) for k, v in CAMERAS.items()})
    data = json.dumps(body).encode()
    deadline = time.time() + retry_s
    while True:
        try:
            req = Request(url + '/predict', data=data, headers={'Content-Type': 'application/json'})
            with urlopen(req, timeout=900) as r:
                out = json.load(r)
            break
        except HTTPError as exc:                       # the server answered with an error: report it, do not retry
            raise RuntimeError(f'server error {exc.code}: {exc.read().decode(errors="replace")[:2000]}') from None
        except (OSError, http.client.HTTPException):   # server restarting (tools/eval_libero.sh restarts dead servers)
            if time.time() > deadline:
                raise
            time.sleep(15)
    a = out['actions']
    return np.asarray(a['action.eef_target'], np.float64), np.asarray(a['action.gripper_open'], np.float64).reshape(-1)


def command(obs, target, openness):
    from scipy.spatial.transform import Rotation
    p = np.asarray(obs['robot0_eef_pos'], np.float64)
    R = quat_xyzw_to_mat(obs['robot0_eef_quat'])
    dp = np.clip((target[:3] - p) / POS_SCALE, -1, 1)
    dr = np.clip(Rotation.from_matrix(quat_xyzw_to_mat(target[3:7]) @ R.T).as_rotvec() / ROT_SCALE, -1, 1)
    g = float(np.clip(1.0 - 2.0 * openness, -1, 1))
    return np.concatenate([dp, dr, [g]]).tolist()


def run(a):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    url = a.url.rstrip('/')
    for _ in range(120):                           # the server may still be loading
        try:
            with urlopen(url + '/health', timeout=30) as r:
                health = json.load(r)
            break
        except OSError:
            time.sleep(10)
    else:
        raise SystemExit(f'{url}/health does not answer')
    # A server started without the converted data roots falls back to 30 fps (see the config); catch that here.
    if float(health.get('action_fps', 0)) != 20.0 or int(health.get('horizon', 0)) != 36:
        raise SystemExit(f'server reports action_fps={health.get("action_fps")} horizon={health.get("horizon")}, '
                         'expected 20 and 36: start it with KAIROS_DATA pointing at the converted LIBERO roots')
    checkpoint = health.get('model', {}).get('checkpoint')

    jobs = []
    for j in a.jobs.split(','):
        if j:
            suite, task_id, episode = j.split(':')
            if suite not in STEP_LIMITS:
                raise SystemExit(f'unknown suite {suite}')
            jobs.append((suite, int(task_id), int(episode)))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get('success') is not None:
                done.add((r['suite'], r['task_id'], r['episode']))

    suites, env, env_key = {}, None, None
    for suite_name, task_id, episode in jobs:
        if (suite_name, task_id, episode) in done:
            continue
        if suite_name not in suites:
            suites[suite_name] = benchmark.get_benchmark_dict()[suite_name]()
        suite = suites[suite_name]
        task = suite.get_task(task_id)
        # init states are numpy arrays saved with torch.save; allow them under torch >= 2.6 (weights_only)
        with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                               type(np.dtype('float64')), type(np.dtype('float32'))]):
            init = suite.get_task_init_states(task_id)
        if env_key != (suite_name, task_id):
            if env is not None:
                env.close()
            bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
            env_key = (suite_name, task_id)
        env.seed(a.seed + episode)
        env.reset()
        obs = env.set_init_state(init[episode])
        for _ in range(NOOP_STEPS):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        limit = STEP_LIMITS[suite_name]
        t0, steps, calls, success, err = time.time(), 0, 0, False, None
        try:
            while steps < limit and not success:
                targets, opens = predict(url, obs, task.language, a.seed * 1000003 + episode * 1000 + calls, a.retry_s)
                calls += 1
                finished = False
                for k in range(min(a.execute_steps, limit - steps)):
                    obs, _, finished, _ = env.step(command(obs, targets[k], opens[k]))
                    steps += 1
                    success = bool(env.check_success())
                    if success or finished:
                        break
                if finished and not success:
                    break
        except Exception as exc:  # noqa: BLE001 - recorded as an error (not scored); a re-run retries it
            err = f'{type(exc).__name__}: {exc}'
        rec = dict(suite=suite_name, task_id=task_id, task=task.language, episode=episode,
                   success=success if err is None else None, steps=steps, policy_calls=calls,
                   seconds=round(time.time() - t0, 1), execute_steps=a.execute_steps, checkpoint=checkpoint, error=err)
        with out.open('a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
    if env is not None:
        env.close()


def summarize(a):
    best = {}
    for f in sorted(glob.glob(os.path.join(a.dir, '**', '*.jsonl'), recursive=True)):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r['suite'], r['task_id'], r['episode'])
            if k not in best or (best[k]['success'] is None and r['success'] is not None):
                best[k] = r
    if not best:
        raise SystemExit(f'no results under {a.dir}')
    per_suite = collections.defaultdict(list)
    per_task = collections.defaultdict(list)
    errors = collections.Counter()
    for (suite, task_id, _), r in best.items():
        if r['success'] is None:
            errors[suite] += 1
        else:
            per_suite[suite].append(bool(r['success']))
            per_task[(suite, task_id)].append(bool(r['success']))
    rows, rates = [], []
    for s in SUITES:
        if s in per_suite or errors[s]:
            v = per_suite.get(s, [])
            rate = 100.0 * sum(v) / max(1, len(v))
            rates.append(rate)
            rows.append(dict(suite=s, success=sum(v), scored=len(v), errors=errors[s], success_rate=round(rate, 2),
                             per_task={t: f'{sum(x)}/{len(x)}' for (ss, t), x in sorted(per_task.items()) if ss == s}))
    summary = dict(checkpoint=next(iter(best.values())).get('checkpoint'), suites=rows,
                   average=round(sum(rates) / len(rates), 2) if len(rows) == len(SUITES) else None)
    Path(a.dir, 'summary.json').write_text(json.dumps(summary, indent=1))
    for r in rows:
        print(f"{r['suite']:15s} {r['success_rate']:6.2f}  ({r['success']}/{r['scored']}, errors {r['errors']})")
    if summary['average'] is not None:
        print(f"{'average':15s} {summary['average']:6.2f}")
    if any(r['errors'] for r in rows):
        print('some episodes ended with an error and are not scored; re-run the same command to retry them', file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='evaluate jobs against one server (LIBERO environment)')
    r.add_argument('--url', required=True)
    r.add_argument('--jobs', required=True, help='comma list of suite:task:episode, e.g. libero_10:0:0,libero_goal:3:17')
    r.add_argument('--execute-steps', type=int, default=16, help='rows of each 36-row chunk to execute')
    r.add_argument('--seed', type=int, default=7)
    r.add_argument('--retry-s', type=float, default=600, help='how long to wait for a restarting server')
    r.add_argument('--output', required=True)
    s = sub.add_parser('summarize', help='success rates of all *.jsonl files under a directory')
    s.add_argument('dir')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else summarize(a)


if __name__ == '__main__':
    main()
