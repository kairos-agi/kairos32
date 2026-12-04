"""RoboCasa50 held-out object / five-scene evaluation with Kairos absolute EEF targets."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from evaluation.client import PolicyClient
from evaluation.robocasa_codec import encode_state
from evaluation.rc50_native_goals import decode_target, NativeGoalController, VERSION
from evaluation.robocasa50_controller import body_target_to_site_rotvec
from evaluation.semantics import result_semantics

SCENES=[(1,1),(2,2),(4,4),(6,9),(7,10)]


def camera_canvas(obs):
    views=[np.asarray(obs[key])[::-1] for key in
        ['robot0_agentview_left_image','robot0_agentview_right_image','robot0_eye_in_hand_image']]
    h,w=views[0].shape[:2]
    if any(view.shape!=(h,w,3) for view in views):
        raise ValueError('RoboCasa cameras must have matching RGB dimensions')
    # Current RoboCasa training leaves use horizontal concatenation; their
    # inherited embodiment prompt describes a different layout. Follow images.
    return np.concatenate(views,axis=1)


def main(*, aligned=False):
    p=argparse.ArgumentParser()
    p.add_argument('--task',default='PnPCounterToCab')
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--episode-offset',type=int,default=0)
    p.add_argument('--max-steps',type=int,default=500)
    p.add_argument('--horizon',type=int,default=36)
    p.add_argument('--execute-steps',type=int,default=8)
    p.add_argument('--seed',type=int,default=195)
    p.add_argument('--url',default='http://127.0.0.1:8008')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if min(args.episodes,args.max_steps,args.execute_steps)<1 or args.execute_steps>args.horizon:
        p.error('Invalid episode or action chunk limits')
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    import robocasa
    import robosuite
    from robocasa.utils.dataset_registry import SINGLE_STAGE_TASK_DATASETS,MULTI_STAGE_TASK_DATASETS
    if args.task not in {**SINGLE_STAGE_TASK_DATASETS,**MULTI_STAGE_TASK_DATASETS}:
        raise ValueError('Task is outside the original RoboCasa50 registry')
    config=json.loads((Path(__file__).resolve().parents[1]/'env/config/robocasa50/controller.json').read_text())
    client=PolicyClient(args.url,timeout=900);health=client.health()
    with output.open('x') as log:
        for trial in range(args.episodes):
            episode=args.episode_offset+trial
            if aligned:
                from evaluation.robocasa_alignment import seed_episode
                seed_episode(args.seed+episode)
            scene=SCENES[(episode//10)%len(SCENES)]
            env=robosuite.make(env_name=args.task,robots='PandaMobile',controller_configs=config,
                camera_names=['robot0_agentview_left','robot0_agentview_right','robot0_eye_in_hand'],
                camera_widths=224,camera_heights=224,has_renderer=False,has_offscreen_renderer=True,
                ignore_done=True,use_object_obs=True,use_camera_obs=True,camera_depths=False,
                seed=args.seed+episode,obj_instance_split='B',generative_textures=None,
                randomize_cameras=False,layout_and_style_ids=(scene,),translucent_robot=False)
            try:
                obs=env.reset()
                for _ in range(10):obs,_,_,_=env.step(np.zeros(env.action_dim))
                controller=env.robots[0].part_controllers['right']
                if controller.name!='OSC_POSE' or controller.control_dim!=6:
                    raise RuntimeError('Expected fixed six-dimensional OSC pose controller')
                # Native controller explicitly supports absolute world poses.
                # This keeps its gains/dynamics and avoids scaled-delta guessing.
                controller.input_type='absolute';controller.input_ref_frame='world'
                controller.goal_pos=None;controller.goal_ori=None
                native_controller=NativeGoalController(env)
                if env.action_dim!=12:raise RuntimeError(f'Unexpected action dimension {env.action_dim}')
                instruction=env.get_ep_meta()['lang']
                if aligned:
                    print(json.dumps(dict(event='episode_initialized',benchmark='robocasa50',
                        task=args.task,episode=episode,alignment_version='robocasa_alignment_v4')),flush=True)
                steps=calls=0;success=False;started=time.monotonic()
                while steps<args.max_steps and not success:
                    anchor_p=np.array(obs['robot0_eef_pos']);anchor_q=np.array(obs['robot0_eef_quat'])
                    state=encode_state(anchor_p,anchor_q,obs['robot0_gripper_qpos'])
                    uas,_=client.predict('robocasa50',state,camera_canvas(obs),instruction,
                        horizon=args.horizon,seed=args.seed+episode*100000+calls)
                    anchor_state=np.r_[obs["robot0_gripper_qpos"],anchor_p,anchor_q]
                    targets=[decode_target(a,anchor_state) for a in uas];calls+=1
                    for target in targets[:min(args.execute_steps,args.max_steps-steps)]:
                        action=native_controller.action(target)
                        obs,_,done,_=env.step(action);steps+=1
                        success=bool(env._check_success())
                        if success or done:break
                    if done:break
                    if aligned and calls%10==0:
                        print(json.dumps(dict(event='episode_progress',benchmark='robocasa50',
                            episode=episode,steps=steps,policy_calls=calls)),flush=True)
                result=dict(benchmark='robocasa50',task=args.task,episode=episode,seed=args.seed+episode,
                    scene=scene,object_split='B',success=success,steps=steps,policy_calls=calls,
                    seconds=time.monotonic()-started,checkpoint=health['checkpoint'],
                    conditioning=health.get('conditioning'),horizon=args.horizon,execute_steps=args.execute_steps,
                    controller=VERSION,source=robocasa.__file__)
                if aligned:
                    result.update(alignment_version='robocasa_alignment_v4',
                        controller=VERSION,
                        initialization_rngs=['environment','python','numpy'])
                result.update(action_contract=VERSION, action_source_offset=0, action_token_offset=1, gripper='original command passthrough', velocity_feedforward=False)
                result.update(result_semantics(health))
                log.write(json.dumps(result)+'\n');log.flush();print(json.dumps(result),flush=True)
            finally:env.close()


if __name__=='__main__':main()
