"""Versioned RoboCasa alignment fixes, independent of production v3 runners."""
import random
import numpy as np
from scipy.spatial.transform import Rotation
from evaluation.robocasa50_controller import body_target_to_site_rotvec

VERSION = 'robocasa_alignment_v4'


def seed_episode(seed):
    random.seed(seed)
    np.random.seed(seed)


def canonical_training_quaternion(value):
    """Match uas_v2.geometry's matrix branch, including the w=0 tie rule."""
    q=np.asarray(value,np.float64)
    if q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<1e-12:
        raise ValueError('Expected a finite nonzero xyzw quaternion')
    x,y,z,w=q/np.linalg.norm(q)
    m=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    tr=np.trace(m)
    if tr>0:
        s=np.sqrt(tr+1)*2
        q=np.array([(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s,.25*s])
    else:
        i=int(np.argmax(np.diag(m)))
        if i==0:
            s=np.sqrt(1+m[0,0]-m[1,1]-m[2,2])*2
            q=np.array([.25*s,(m[0,1]+m[1,0])/s,(m[0,2]+m[2,0])/s,(m[2,1]-m[1,2])/s])
        elif i==1:
            s=np.sqrt(1-m[0,0]+m[1,1]-m[2,2])*2
            q=np.array([(m[0,1]+m[1,0])/s,.25*s,(m[1,2]+m[2,1])/s,(m[0,2]-m[2,0])/s])
        else:
            s=np.sqrt(1-m[0,0]-m[1,1]+m[2,2])*2
            q=np.array([(m[0,2]+m[2,0])/s,(m[1,2]+m[2,1])/s,.25*s,(m[1,0]-m[0,1])/s])
    q/=max(np.linalg.norm(q),1e-12)
    if q[3]<0:q=-q
    return q.astype(np.float32)


class PoseTrajectoryTracker:
    """Add bounded reference-velocity feedforward to the installed OSC PD law.

    OSC uses kp*(goal-position)-kd*velocity. Setting goal to
    reference+(kd/kp)*reference_velocity restores the missing desired velocity.
    Native kp/kd, torque limits, physics steps and episode budget are unchanged.
    Derivatives span chunk boundaries; a new instance starts each episode.
    """
    def __init__(self, arm, dt):
        self.dt=float(dt)
        if np.any(np.asarray(arm.kp)<=0):raise ValueError('OSC kp must be positive')
        self.ratio=np.asarray(arm.kd,dtype=float)/np.asarray(arm.kp,dtype=float)
        if self.dt<=0 or self.ratio.shape!=(6,) or not np.isfinite(self.ratio).all() or np.any(self.ratio<0):
            raise ValueError('Expected finite positive OSC gains and timestep')
        self.limit=np.maximum(np.abs(arm.output_min),np.abs(arm.output_max))
        self.previous_position=None
        self.previous_rotation=None

    def target(self, position, rotation, current_position, current_rotation, frame_velocity=None):
        position=np.asarray(position,dtype=float)
        if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError('Invalid target position')
        rotation=Rotation.from_rotvec(rotation)
        previous_position=self.previous_position if self.previous_position is not None else np.asarray(current_position)
        previous_rotation=self.previous_rotation if self.previous_rotation is not None else Rotation.from_matrix(current_rotation)
        velocity=(position-previous_position)/self.dt
        angular=(rotation*previous_rotation.inv()).as_rotvec()/self.dt
        reference_velocity=np.r_[velocity,angular]
        if frame_velocity is not None:
            frame_velocity=np.asarray(frame_velocity,dtype=float)
            if frame_velocity.shape!=(6,) or not np.isfinite(frame_velocity).all():
                raise ValueError('Invalid controller-frame velocity')
            # Native mobile OSC damps EEF velocity relative to the arm base.
            reference_velocity-=frame_velocity
        offset=np.clip(self.ratio*reference_velocity,-self.limit,self.limit)
        self.previous_position=position.copy()
        self.previous_rotation=rotation
        return position+offset[:3],(Rotation.from_rotvec(offset[3:])*rotation).as_rotvec()


def future_world_pose(target):
    base=np.asarray(target['chassis_pose'])
    rotation=Rotation.from_quat(base[3:])
    return base[:3]+rotation.apply(target['eef_position']),rotation*Rotation.from_quat(target['eef_quaternion'])


class AlignedPandaController:
    def __init__(self,env):
        self.env=env
        self.robot=env.robots[0]
        arm=self.robot.part_controllers['right']
        if arm.name!='OSC_POSE' or arm.control_dim!=6:raise ValueError('Expected OSC_POSE')
        arm.input_type='absolute';arm.input_ref_frame='world'
        arm.goal_pos=arm.goal_ori=None
        self.tracker=PoseTrajectoryTracker(arm,1/env.control_freq)

    def action(self,target,obs):
        sim=self.env.sim;robot=self.robot
        site=robot.eef_site_id['right']
        site_matrix=sim.data.site_xmat[site].reshape(3,3)
        rotation=body_target_to_site_rotvec(target['eef_quaternion'],
            sim.data.get_body_xmat(robot.robot_model.eef_name['right']),site_matrix)
        position,rotation=self.tracker.target(target['eef_position'],rotation,
            sim.data.site_xpos[site],site_matrix)
        openness=np.clip(np.max(np.abs(obs['robot0_gripper_qpos']))/.04,0,1)
        error=openness-target['gripper_openness']
        grip=0 if abs(error)<.025 else float(np.sign(error))
        return np.r_[position,rotation,grip,0,0,0,0,-1]
