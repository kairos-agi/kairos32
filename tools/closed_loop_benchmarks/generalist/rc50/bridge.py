"""Kairos 440k policy interface for the original RLDX kitchen rollout/wrappers."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation
from rldx.eval import rollout_policy as rp
from evaluation.client import PolicyClient
from evaluation.rc50_native_goals import decode_target
from evaluation.robocasa_codec import encode_state
from egl_release import install
from frame_quality import band_score, BAND_LIMIT

OFFICIAL_CREATE = rp.create_eval_env
OFFICIAL_GET = rp.get_gym_env
CAMERAS = ('video.res256_image_side_0', 'video.res256_image_side_1', 'video.res256_image_wrist_0')
LANG = 'annotation.human.action.task_description'
PREDICT, EXECUTE = 36, 24

def event(task, lane, payload):
    folder = Path(os.environ['RC_AUDIT']) / os.environ['RC_PASS'] / task
    folder.mkdir(parents=True, exist_ok=True)
    # Each process appends one small line; policy and simulation use separate files.
    name = f"lane{lane}-{payload['event']}.jsonl"
    with (folder / name).open('a') as f:
        f.write(json.dumps(payload, allow_nan=False, default=str) + '\n')

class KairosTargets(gym.Wrapper):
    """Only translate the policy I/O. Keep Groot's simulator, native controller, reset and reward."""
    def __init__(self, env, lane, task, owed):
        super().__init__(env)
        self.lane, self.task, self.owed = lane, task, list(owed)
        self.raw = env.unwrapped.env
        self.action_space = gym.spaces.Dict({'kairos_goal': gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float64)})
        self.observation_space = gym.spaces.Dict({**env.observation_space.spaces, 'state.kairos_clock':gym.spaces.Box(-1, 2**31-1, shape=(3,), dtype=np.int64)})
    def stamp(self, obs):
        obs['state.kairos_clock'] = np.array([self.actual_seed, self.step_num, self.ep], dtype=np.int64)
        return obs
    def reset(self, *, seed=None, options=None):
        assert seed is not None, 'RLDX VideoRecordingWrapper must supply the reset seed'
        reference = os.environ.get('RC50_REFERENCE_CASE') == '1'
        if reference:
            import random
            seed = 231
            random.seed(seed); np.random.seed(seed)
            self.raw.seed = seed; self.raw.rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        self.ep = self.owed.pop(0) if self.owed else -1
        if reference and self.ep == 0: self.ep = 36
        self.actual_seed, self.step_num = int(seed), 0
        # RLDX sets both the global RNGs and the robosuite env RNG before reset.
        assert int(self.raw.seed) == self.actual_seed, (self.raw.seed, seed)
        assert self.raw.obj_instance_split == 'B'
        rob = self.raw.robots[0]; arm = rob.part_controllers['right']
        assert arm.name == 'OSC_POSE' and arm.input_type == 'delta' and arm.input_ref_frame == 'base'
        assert arm.impedance_mode == 'fixed' and arm._goal_update_mode == 'achieved'
        assert np.allclose(arm.output_max, [.05]*3+[.5]*3) and np.allclose(arm.output_min, -np.asarray(arm.output_max))
        assert np.allclose(arm.input_max, 1) and np.allclose(arm.input_min, -1)
        if self.ep >= 0:
            assert self.actual_seed == (231 if reference else (42+self.lane)*100000+self.ep-1), (self.lane,self.ep,seed)
            state=hashlib.sha256()
            for v in (self.raw.sim.data.qpos,self.raw.sim.data.qvel,self.raw.sim.model.body_pos,self.raw.sim.model.body_quat):
                state.update(np.ascontiguousarray(v,dtype='<f8').tobytes())
            row=dict(event='init', episode=self.ep, lane=self.lane, seed=self.actual_seed, constructor_seed=42+self.lane,
                scene=[int(self.raw.layout_id),int(self.raw.style_id)], init_sha256=state.hexdigest(), object_split='B')
            assert tuple(row['scene']) in ((1,1),(2,2),(4,4),(6,9),(7,10))
            event(self.task,self.lane,row)
            if reference and (self.task != 'PnPCounterToSink' or self.lane != 0 or self.ep != 36 or row['scene'] != [2,2] or row['init_sha256'] != 'cde97012391b074a769fc28eaa050005b15c2591facc004e651a2391eb57bad5'):
                raise ValueError(f'Reference initialization mismatch: {row}')
        return self.stamp(obs), info
    def step(self, act):
        # Invert the training target at the achieved pose, using RLDX's unmodified
        # native base-frame OSC limits, mode and gripper/action mapping.
        target=np.asarray(act['kairos_goal']); rob=self.raw.robots[0]; arm=rob.part_controllers['right']; d=self.raw.sim.data
        site=rob.eef_site_id['right']; pos=d.site_xpos[site]; body=d.get_body_xmat(rob.robot_model.eef_name['right'])
        _, base = rob.composite_controller.get_controller_base_pose('right')
        dp=base.T @ (target[:3]-pos)
        dr=Rotation.from_matrix(base.T @ Rotation.from_quat(target[3:7]).as_matrix() @ body.T @ base).as_rotvec()
        delta=np.clip(np.r_[dp,dr]/arm.output_max,-1,1)
        cmd={'action.end_effector_position':delta[:3],'action.end_effector_rotation':delta[3:],
             'action.gripper_close':np.array([float(target[7]>=0)]),'action.base_motion':np.zeros(4),'action.control_mode':np.zeros(1)}
        obs,reward,terminated,truncated,info=self.env.step(cmd)
        self.step_num+=1
        if os.environ.get('RC50_REFERENCE_CASE') and self.ep == 36 and (terminated or truncated or info.get('success') or self.step_num==720):
            event(self.task,self.lane,dict(event='end',step=self.step_num,success=bool(info.get('success'))))
        return self.stamp(obs),reward,terminated,truncated,info

def create_env(*args, **kwargs):
    # Top-level by design: RLDX uses multiprocessing spawn. Install in each lane.
    install()
    lane=kwargs['env_idx']; name=kwargs['env_name']; task=name.split('/')[-1].removesuffix('_PandaOmron_Env')
    owed=kwargs['episode_id_queue']; assert owed is not None
    def get(*a,**kw): return KairosTargets(OFFICIAL_GET(*a,**kw),lane,task,owed)
    old=rp.get_gym_env;rp.get_gym_env=get
    try: return OFFICIAL_CREATE(*args,**kwargs)
    finally: rp.get_gym_env=old

class Translation:
    @staticmethod
    def observation(x): return x
    @staticmethod
    def env_action(x): return x

class Policy:
    def __init__(self,url,task,start_lane):
        self.client=PolicyClient(url,timeout=900);self.task=task;self.start_lane=start_lane
        self.pool=ThreadPoolExecutor(max_workers=5)
    def get_rtc(self): return None
    def get_memory(self): return None
    def reset(self): pass
    def get_modality_config(self): return {}
    def get_action(self,obs,options=None):
        def one(i):
            seed,steps,ep=map(int,obs['state.kairos_clock'][i,-1]);lane=self.start_lane+i
            images=[obs[k][i,-1] for k in CAMERAS]; scores=[band_score(v) for v in images]
            if ep>=0 and (not steps or max(scores)>=BAND_LIMIT):
                event(self.task,lane,dict(event='input',episode=ep,seed=seed,step=steps,scores=scores,bad=max(scores)>=BAND_LIMIT))
            pos=obs['state.end_effector_position_absolute'][i,-1].reshape(3);quat=obs['state.end_effector_rotation_absolute'][i,-1].reshape(4);grip=obs['state.gripper_qpos'][i,-1].reshape(2)
            # Drained vector lanes may still be stepped by RLDX but are never recorded/scored.
            if ep<0: return np.tile(np.r_[pos,quat,-1.],(EXECUTE,1))
            state=encode_state(pos,quat,grip); canvas=np.concatenate(images,axis=1); prompt=obs[LANG][i]
            assert isinstance(prompt,str) and prompt and canvas.shape==(256,768,3)
            pred,_=self.client.predict('robocasa50',state,canvas,prompt,horizon=PREDICT,seed=seed*1000+steps//EXECUTE)
            anchor=np.r_[grip,pos,quat]; goals=[decode_target(a,anchor) for a in pred[:EXECUTE]]
            return np.array([np.r_[g['eef_position'],g['eef_quaternion'],g['gripper_command']] for g in goals])
        batch=len(obs['state.kairos_clock']);return {'kairos_goal':np.stack(list(self.pool.map(one,range(batch))))},{}
