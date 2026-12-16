"""LIBERO closed-loop evaluation via the separately running Kairos HTTP service."""
import argparse
import json
import math
import os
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


def execute_chunk(env, predictions, anchor, observation, step_limit,
                  frames=None, wrist_frames=None, live_hook=None, viewer=None):
    """Hold the target anchor fixed and decode against each new observation."""
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or predictions.shape[1] != 256 or not len(predictions):
        raise ValueError('Expected a nonempty LIBERO UAS action chunk [T,256]')
    if not 1 <= step_limit <= len(predictions):
        raise ValueError('Execution limit must fit the predicted action chunk')
    success, done, used = False, False, 0
    for prediction in predictions[:step_limit]:
        step_start = time.monotonic() if viewer is not None else None
        current = state_from_observation(observation)
        command = decode_action(prediction, anchor, current)
        observation, _, done, _ = env.step(command.tolist())
        used += 1
        if frames is not None:
            frames.append(np.ascontiguousarray(observation['agentview_image'][::-1,::-1]))
        if wrist_frames is not None:
            wrist_frames.append(np.ascontiguousarray(observation['robot0_eye_in_hand_image'][::-1,::-1]))
        if live_hook is not None:
            live_hook(observation)
        if viewer is not None:
            # Canonical launch_passive usage: sync from the loop that steps physics,
            # and throttle execution to wall-clock ~20Hz for human viewing.
            if viewer.is_running():
                viewer.sync()
            delay = 0.05 - (time.monotonic() - step_start)
            if delay > 0:
                time.sleep(delay)
        success = bool(env.check_success())
        if success or done:
            break
    return observation, used, success, bool(done)


def compose_frame(agentview, wrist, task_name, step, call, gripper, success):
    """[agentview | wrist] side-by-side at native render resolution, with status annotations."""
    import cv2
    canvas = np.concatenate([agentview, wrist], axis=1)
    canvas = cv2.copyMakeBorder(canvas, 44, 36, 0, 0, cv2.BORDER_CONSTANT, value=(16, 16, 16))
    title = task_name if len(task_name) <= 72 else task_name[:69] + '...'
    cv2.putText(canvas, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    state_text = f'step {step:3d}  policy_call {call}  gripper {gripper:.2f}'
    color = (96, 224, 96) if success else (224, 224, 224)
    if success:
        state_text += '   SUCCESS'
    cv2.putText(canvas, state_text, (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'agentview', (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'wrist', (agentview.shape[1] + 10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 200, 255), 1, cv2.LINE_AA)
    return canvas


def write_video(path, frames, wrist_frames, task_name, grippers, calls, success, fps=15):
    import cv2
    canvas0 = compose_frame(frames[0], wrist_frames[0], task_name, 0, 0, grippers[0], success)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (canvas0.shape[1], canvas0.shape[0]))
    for i, (f, wf) in enumerate(zip(frames, wrist_frames)):
        writer.write(cv2.cvtColor(
            compose_frame(f, wf, task_name, i, calls[i] if i < len(calls) else calls[-1],
                          grippers[i] if i < len(grippers) else grippers[-1], success),
            cv2.COLOR_RGB2BGR))
    writer.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', choices=['libero','libero_plus'], default='libero')
    p.add_argument('--gripper-contract', choices=[GRIPPER_CONTRACT], default=GRIPPER_CONTRACT)
    p.add_argument('--suite', choices=['libero_spatial','libero_object','libero_goal','libero_10'], default='libero_spatial')
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--episode-offset', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=220)
    p.add_argument('--execute-steps', type=int, default=24)
    p.add_argument('--horizon', type=int, default=36)
    p.add_argument('--denoising-steps', type=int, choices=[5], default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--url', default='http://127.0.0.1:8008')
    p.add_argument('--native-view', action='store_true',
                   help='Demo/debug only: open a real-time MuJoCo viewer window '
                        '(requires a display); simulation runs at wall-clock ~20Hz and '
                        'the window stays open after the run until closed')
    p.add_argument('--record-video', action='store_true',
                   help='Write an annotated [agentview|wrist] mp4 next to the output, '
                        'from the native 256x256 observations (requires opencv-python)')
    p.add_argument('--live', action='store_true',
                   help='Write a live preview (latest.jpg refreshed every step, '
                        'preview.mp4 refreshed after each policy chunk) while running '
                        '(requires opencv-python)')
    p.add_argument('--live-dir', default='results/live')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if not 1 <= args.execute_steps <= args.horizon or min(args.episodes, args.max_steps) < 1 or args.episode_offset < 0:
        p.error('Invalid action chunk or episode count')
    if args.record_video or args.live:
        try:
            import cv2  # noqa: F401
        except ImportError as exc:
            raise SystemExit('opencv-python is required for --record-video and --live') from exc
    if args.native_view:
        # pyGLFW's wheel bundles both Wayland and X11 variants of libglfw and
        # auto-loads the Wayland-only build on Wayland sessions, whose window
        # handling is fragile (mouse events crash the window). Select the X11
        # build explicitly before glfw is first imported, and detach the session
        # so GLFW picks X11/XWayland.
        os.environ['PYGLFW_LIBRARY_VARIANT'] = 'x11'
        os.environ.pop('WAYLAND_DISPLAY', None)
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
                             camera_heights=256, camera_widths=256,
                             # Only with the --native-view demo flag: robosuite's default
                             # hard_reset=True rebuilds the whole MjSim on every reset,
                             # which would leave the viewer attached to dead objects
                             # (frozen picture). In-place reset keeps the same objects
                             # alive for the viewer. Evaluation runs without the flag
                             # keep the stock hard_reset=True.
                             hard_reset=not args.native_view)
    native_viewer = None
    if args.native_view:
        import mujoco
        import mujoco.viewer
        # robosuite wraps the official bindings; the viewer needs the raw objects.
        native_viewer = mujoco.viewer.launch_passive(env.sim.model._model, env.sim.data._data)
        # Seed a free camera from the policy's agentview viewpoint. A FIXED camera
        # ignores all mouse interaction; a seeded FREE one starts at the same
        # vantage but supports drag/zoom like any native viewer.
        model = env.sim.model._model
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'agentview')
        if cam_id >= 0:
            try:
                cam = native_viewer.cam
            except AttributeError:
                cam = native_viewer._cam
            pos = model.cam_pos0[cam_id]
            view = -model.cam_mat0[cam_id].reshape(3, 3)[:, 2]
            dist = 0.9
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = pos + view * dist
            cam.distance = dist
            cam.elevation = math.degrees(math.asin(max(-1.0, min(1.0, float(view[2])))))
            cam.azimuth = math.degrees(math.atan2(float(view[0]), -float(view[1])))
    record = args.record_video or args.live
    def gripper_openness(o):
        return float(np.clip(np.abs(np.asarray(o['robot0_gripper_qpos'])).mean() / 0.04, 0, 1))
    try:
        with output.open('x') as log:
            for episode in range(args.episode_offset, args.episode_offset + args.episodes):
                env.seed(args.seed + episode)
                env.reset()
                obs = env.set_init_state(initial[episode])
                validate_controller(env.robots[0].controller)
                for _ in range(10):
                    obs, _, _, _ = env.step([0,0,0,0,0,0,-1])
                    if native_viewer is not None and native_viewer.is_running():
                        native_viewer.sync()
                if native_viewer is not None and native_viewer.is_running():
                    native_viewer.sync()
                started = time.monotonic()
                steps, calls, success = 0, 0, False
                frames = [np.ascontiguousarray(obs['agentview_image'][::-1,::-1])] if record else None
                wrist_frames = [np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])] if record else None
                grippers = [gripper_openness(obs)] if record else None
                call_ids = [0] if record else None
                live_hook = None
                if args.live:
                    live_dir = Path(args.live_dir)
                    live_dir.mkdir(parents=True, exist_ok=True)
                    def live_hook(o):
                        frame = compose_frame(
                            np.ascontiguousarray(o['agentview_image'][::-1,::-1]),
                            np.ascontiguousarray(o['robot0_eye_in_hand_image'][::-1,::-1]),
                            task.name, len(frames), calls, gripper_openness(o), False)
                        import cv2 as _cv2
                        ok, buf = _cv2.imencode('.jpg', frame, [int(_cv2.IMWRITE_JPEG_QUALITY), 90])
                        if ok:
                            tmp = live_dir / 'latest.jpg'
                            buf.tofile(str(tmp) + '.tmp')
                            os.replace(str(tmp) + '.tmp', str(tmp))
                    live_hook(obs)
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
                        min(args.execute_steps, args.max_steps - steps),
                        frames=frames, wrist_frames=wrist_frames, live_hook=live_hook,
                        viewer=native_viewer)
                    if args.live:
                        write_video(Path(args.live_dir)/'preview.mp4', frames, wrist_frames,
                                    task.name, grippers, call_ids, success)
                    if grippers is not None:
                        grippers.extend([gripper_openness(obs)] * used)
                        call_ids.extend([calls] * used)
                    steps += used
                    print(f'[episode {episode}] call {calls} executed {used} steps (total {steps}) success={success}', flush=True)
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
                if args.record_video:
                    video_path = output.with_name(f'{output.stem}_ep{episode}.mp4')
                    write_video(video_path, frames, wrist_frames, task.name, grippers, call_ids, success)
                    result['video'] = str(video_path)
                log.write(json.dumps(result)+'\n'); log.flush()
                print(json.dumps(result), flush=True)
    finally:
        if native_viewer is not None:
            if native_viewer.is_running():
                print('[viewer] run finished; window stays open until you close it', flush=True)
                try:
                    while native_viewer.is_running():
                        native_viewer.sync()
                        time.sleep(1 / 30)
                except Exception:
                    pass  # sim torn down during shutdown
            native_viewer.close()
        env.close()


if __name__ == '__main__':
    main()
