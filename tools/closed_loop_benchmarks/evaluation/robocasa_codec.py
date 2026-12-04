"""RoboCasa UAS EEF/chassis targets; simulator controller conversion is separate.

Unlike LIBERO's native OSC encoding, these EEF channels encode absolute state
and chunk-anchor-relative future poses. Rotation6D concatenates two columns.
All quaternions at this boundary use xyzw.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _vector(value, width):
    value = np.asarray(value, np.float32)
    if value.shape != (width,) or not np.isfinite(value).all():
        raise ValueError(f'Expected finite vector of length {width}')
    return value


def _quat(value):
    value = _vector(value,4)
    if np.linalg.norm(value)<1e-8:
        raise ValueError('Zero quaternion')
    return Rotation.from_quat(value)


def encode_state(eef_position, eef_quaternion, gripper_qpos, chassis_pose=None):
    result = np.zeros(256,np.float32)
    result[14:17] = _vector(eef_position,3)
    matrix = _quat(eef_quaternion).as_matrix()
    result[17:23] = matrix[:,:2].T.reshape(6)
    grip = _vector(gripper_qpos,2)
    result[32] = np.clip(np.max(np.abs(grip))/.04,0,1)
    if chassis_pose is not None:
        pose = _vector(chassis_pose,7)
        result[137:140] = pose[:3]
        quat = _quat(pose[3:]).as_quat()
        result[140:144] = quat if quat[3]>=0 else -quat
    return result


def _rotation6d(values):
    first, second = values[:3].astype(float).copy(), values[3:].astype(float).copy()
    if np.linalg.norm(first)<1e-8:
        raise ValueError('Degenerate predicted EEF rotation')
    first /= np.linalg.norm(first)
    second -= first*np.dot(first,second)
    if np.linalg.norm(second)<1e-8:
        raise ValueError('Degenerate predicted EEF rotation')
    second /= np.linalg.norm(second)
    return np.stack([first,second,np.cross(first,second)],axis=1)


def decode_targets(action_uas, anchor_position, anchor_quaternion, anchor_chassis=None):
    values = np.asarray(action_uas,np.float32)
    if values.ndim!=2 or values.shape[1]!=256 or not np.isfinite(values).all():
        raise ValueError('Expected finite [horizon,256] predictions')
    position = _vector(anchor_position,3)
    rotation = _quat(anchor_quaternion).as_matrix()
    targets = []
    for action in values:
        target = dict(eef_position=position+action[14:17],
            eef_quaternion=Rotation.from_matrix(_rotation6d(action[17:23])@rotation).as_quat(),
            gripper_openness=float(np.clip(action[32],0,1)))
        if anchor_chassis is not None:
            base = _vector(anchor_chassis,7)
            target['chassis_pose'] = np.r_[base[:3]+action[137:140],
                (_quat(action[140:144])*_quat(base[3:])).as_quat()]
        targets.append(target)
    return targets
