"""Frozen numeric training oracle; test-only, never imported by inference.
Original source SHA256: a0c903a227f797b16f739793e4bbf3b042a0ef0c24c7550de04f24717b6f6036
"""
import numpy as np
from scipy.spatial.transform import Rotation
UAS_VERSION="uas_wholebody_20260910"
ACTIVE = [*range(14, 23), 32]
OSC_OUTPUT_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5], dtype=np.float32)

def rot6d(matrix):
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)

def action_gripper_open01(signed):
    signed = np.asarray(signed, dtype=np.float32)
    if not np.isfinite(signed).all() or np.any(np.abs(signed) > 1):
        raise ValueError('Signed LIBERO gripper command must be within [-1,1]')
    return np.clip((1.0 - signed) / 2.0, 0.0, 1.0)

def encode_window(states, signed_actions):
    (s, a) = (np.asarray(states, np.float32), np.asarray(signed_actions, np.float32))
    if s.shape != (len(a), 8) or a.shape != (len(s), 7) or (not len(s)):
        raise ValueError('Expected nonempty state [T,8], action [T,7]')
    if not np.isfinite(s).all() or not np.isfinite(a).all() or np.any(np.abs(a[:, 6]) > 1):
        raise ValueError('Invalid numeric LIBERO window')
    R = Rotation.from_rotvec(s[:, 3:6]).as_matrix()
    physical_delta = np.clip(a[:, :6], -1.0, 1.0) * OSC_OUTPUT_SCALE
    target_R = Rotation.from_rotvec(physical_delta[:, 3:6]).as_matrix() @ R
    sv = np.zeros((len(s), 256), np.float32)
    av = np.zeros_like(sv)
    mask = np.zeros_like(sv, bool)
    mask[:, ACTIVE] = True
    sv[:, 14:17] = s[:, :3]
    sv[:, 17:23] = rot6d(R)
    sv[:, 32] = np.clip(np.abs(s[:, 6]) / 0.04, 0, 1)
    av[:, 14:17] = s[:, :3] + physical_delta[:, :3] - s[0, :3]
    av[:, 17:23] = rot6d(target_R @ R[0].T)
    av[:, 32] = action_gripper_open01(a[:, 6])
    return dict(robot_state=sv, robot_action=av, robot_state_mask=mask, robot_action_mask=mask.copy(), arm_control_mode='eef', uas_version=UAS_VERSION, eef_action_representation='relative_to_chunk_anchor_so3', action_anchor='chunk_start_state_t')
