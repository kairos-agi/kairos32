"""Invert the actual LiberoPlusMapper / LiberoPublishedMapper encoding.

All inputs here are physical (denormalized) UAS values. Training uses the
row-major flattening of the first TWO COLUMNS, not two concatenated columns.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _array(value, width):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim < 1 or value.shape[-1] != width or not np.isfinite(value).all():
        raise ValueError(f"Expected finite array with last dimension {width}")
    return value


def encode_state(state):
    state = _array(state, 8)
    result = np.zeros((*state.shape[:-1], 256), dtype=np.float32)
    result[..., 23:26] = state[..., :3]
    matrices = Rotation.from_rotvec(state[..., 3:6].reshape(-1, 3)).as_matrix()
    result[..., 26:32] = matrices[..., :2].reshape(*state.shape[:-1], 6)
    result[..., 32:34] = state[..., 6:8]
    return result


def decode_action(action, gripper_contract="native_signed"):
    if gripper_contract not in ("native_signed", "published_open01_v1"):
        raise ValueError("Unknown LIBERO gripper contract")
    action = _array(action, 256)
    columns = action[..., 26:32].reshape(-1, 3, 2).astype(np.float64)
    first, second = columns[..., 0], columns[..., 1]
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Degenerate predicted rotation first column")
    first /= norm
    second -= (first * second).sum(-1, keepdims=True) * first
    norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Degenerate predicted rotation second column")
    second /= norm
    matrices = np.stack((first, second, np.cross(first, second)), axis=-1)
    result = np.empty((*action.shape[:-1], 7), dtype=np.float32)
    result[..., :3] = action[..., 23:26]
    result[..., 3:6] = Rotation.from_matrix(matrices).as_rotvec().reshape(*action.shape[:-1], 3)
    result[..., 6] = action[..., 33]
    if gripper_contract == "published_open01_v1":
        # Frozen Published checkpoints learned open=1 / closed=0.
        # Robosuite commands require open=-1 / closed=+1.
        result[..., 6] = 1.0 - 2.0 * np.clip(action[..., 33], 0.0, 1.0)
    return result
