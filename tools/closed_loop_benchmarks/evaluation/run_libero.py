"""LIBERO closed-loop evaluation via the separately running Kairos HTTP service."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from evaluation.client import PolicyClient
from evaluation.libero_uas_codec import (CONTRACT, GRIPPER_CONTRACT, encode_state,
    decode_action, state_from_observation, validate_controller)
from evaluation.semantics import result_semantics


def validate_service_contract(health):
    expected = dict(action=CONTRACT, gripper=GRIPPER_CONTRACT, rot6d='column_major')
    if health.get('libero_contract') != expected:
        raise ValueError(f'Policy service does not implement the training LIBERO UAS contract: {health.get("libero_contract")}')


def execute_chunk(env, predictions, anchor, observation, step_limit):
    """Hold the target anchor fixed and decode against each new observation."""
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or predictions.shape[1] != 256 or not len(predictions):
        raise ValueError('Expected a nonempty LIBERO UAS action chunk [T,256]')
    if not 1 <= step_limit <= len(predictions):
        raise ValueError('Execution limit must fit the predicted action chunk')
    success, done, used = False, False, 0
    for prediction in predictions[:step_limit]:
        current = state_from_observation(observation)
        command = decode_action(prediction, anchor, current)
        observation, _, done, _ = env.step(command.tolist())
        used += 1
        success = bool(env.check_success())
        if success or done:
            break
    return observation, used, success, bool(done)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', choices=['libero','libero_plus'], default='libero')
    p.add_argument('--gripper-contract', choices=[GRIPPER_CONTRACT], default=GRIPPER_CONTRACT)
    p.add_argument('--suite', choices=['libero_spatial','libero_object','libero_goal','libero_10'], default='libero_spatial')
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--episode-offset', type=int, default=0)
    # NOTE: the defaults below differ from the published evaluation protocol,
    # which uses per-suite step budgets (spatial 220, object 280, goal 300,
    # libero_10 520) and predict 36 / execute 16 before replanning. The
    # one-click launcher applies them automatically:
    #   bash examples/libero/run.sh
    # (budget table: evaluation/full_suite.py; protocol: docs/EVALUATION.md)
    p.add_argument('--max-steps', type=int, default=220)
    p.add_argument('--execute-steps', type=int, default=24)
    p.add_argument('--horizon', type=int, default=36)
    p.add_argument('--denoising-steps', type=int, choices=[5], default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--url', default='http://127.0.0.1:8008')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if not 1 <= args.execute_steps <= args.horizon or min(args.episodes, args.max_steps) < 1 or args.episode_offset < 0:
        p.error('Invalid action chunk or episode count')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    source = Path(benchmark.__file__).resolve()
    if args.benchmark == 'libero_plus' and 'LIBERO-plus' not in source.parts:
        raise RuntimeError(f'LIBERO Plus requested but ordinary LIBERO imported: {source}')
    if args.benchmark == 'libero' and 'LIBERO-plus' in source.parts:
        raise RuntimeError('Ordinary LIBERO requested but Plus imported')
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task)
    import torch
    # Official initial-state files contain NumPy arrays. Keep PyTorch 2.6's
    # restricted loader and allow only the NumPy types used by those arrays.
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct,
            np.ndarray, np.dtype, type(np.dtype('float64')), type(np.dtype('float32'))]):
        initial = suite.get_task_init_states(args.task)
    if args.episode_offset + args.episodes > len(initial):
        raise ValueError('Requested episodes exceed available fixed initial states')
    client = PolicyClient(args.url, timeout=900)
    health = client.health()
    validate_service_contract(health)
    env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),
                             camera_heights=256, camera_widths=256)
    try:
        with output.open('x') as log:
            for episode in range(args.episode_offset, args.episode_offset + args.episodes):
                env.seed(args.seed + episode)
                env.reset()
                obs = env.set_init_state(initial[episode])
                validate_controller(env.robots[0].controller)
                for _ in range(10):
                    obs, _, _, _ = env.step([0,0,0,0,0,0,-1])
                started = time.monotonic()
                steps, calls, success = 0, 0, False
                while steps < args.max_steps and not success:
                    anchor = state_from_observation(obs)
                    # Match the published LIBERO image convention and native
                    # training canvas: main camera, then wrist camera horizontally.
                    image = np.concatenate([np.ascontiguousarray(obs[key][::-1,::-1])
                                            for key in ['agentview_image','robot0_eye_in_hand_image']], axis=1)
                    uas, metadata = client.predict(args.benchmark, encode_state(anchor), image,
                        task.language,
                        horizon=args.horizon, seed=args.seed + episode * 100000 + calls,
                        denoising_steps=args.denoising_steps)
                    calls += 1
                    obs, used, success, done = execute_chunk(env, uas, anchor, obs,
                        min(args.execute_steps, args.max_steps - steps))
                    steps += used
                    if done and not success:
                        break
                result = dict(benchmark=args.benchmark, source=str(source), suite=args.suite, task=task.name, episode=episode, seed=args.seed+episode,
                              success=success, steps=steps, policy_calls=calls,
                              seconds=time.monotonic()-started, checkpoint=health['checkpoint'],
                              conditioning=health.get('conditioning'), horizon=args.horizon,
                              execute_steps=args.execute_steps, gripper_contract=args.gripper_contract,
                              simulator_gripper_contract='native_signed', action_contract=CONTRACT,
                              action_anchor='chunk_start_state_t', denoising_steps=args.denoising_steps)
                result.update(result_semantics(health))
                log.write(json.dumps(result)+'\n'); log.flush()
                print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
