"""Invert the UAS-aligned LIBERO training mapper for both LIBERO variants.

Inputs and outputs use *denormalized* UAS values. The action target is relative
to the state at the beginning of one policy request. Keep that anchor fixed
while executing a chunk, but pass the latest observed state to ``decode_action``
immediately before each simulator step. Native OSC commands are relative to
that latest state, not to the beginning of the chunk.
"""
import numpy as np
from scipy.spatial.transform import Rotation


CONTRACT = 'libero_wholebody_chunk_anchor_v2_osc_scaled'
GRIPPER_CONTRACT = 'openness_0_closed_1_open'
UAS_VERSION = 'uas_wholebody_20260910'
ACTIVE = (*range(14, 23), 32)
OSC_OUTPUT_SCALE = np.array([.05, .05, .05, .5, .5, .5], np.float64)


def _array(value, width):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim < 1 or value.shape[-1] != width or not np.isfinite(value).all():
        raise ValueError(f'Expected finite array with last dimension {width}')
    return value


def state_from_observation(observation):
    """Read official LIBERO observations (EEF quaternion is xyzw)."""
    position = _array(observation['robot0_eef_pos'], 3)
    quaternion = _array(observation['robot0_eef_quat'], 4)
    fingers = _array(observation['robot0_gripper_qpos'], 2)
    if position.shape != (3,) or quaternion.shape != (4,) or fingers.shape != (2,):
        raise ValueError('Expected one LIBERO simulator observation')
    rotation = Rotation.from_quat(quaternion).as_rotvec()
    return np.concatenate((position, rotation, fingers)).astype(np.float32)


def encode_state(state):
    """Match training ``encode_window`` state: left EEF plus one gripper."""
    state = _array(state, 8)
    result = np.zeros((*state.shape[:-1], 256), np.float32)
    matrix = Rotation.from_rotvec(state[..., 3:6].reshape(-1, 3)).as_matrix()
    matrix = matrix.reshape(*state.shape[:-1], 3, 3)
    result[..., 14:17] = state[..., :3]
    result[..., 17:23] = np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)
    result[..., 32] = np.clip(np.abs(state[..., 6]) / .04, 0., 1.)
    return result


def _rotation_from_columns(values):
    """Project concatenated first/second columns to SO(3), never row-major."""
    first, second = values[..., :3].copy(), values[..., 3:].copy()
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError('Degenerate UAS rotation first column')
    first /= norm
    second -= np.sum(first * second, axis=-1, keepdims=True) * first
    norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError('Degenerate UAS rotation second column')
    second /= norm
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def decode_action(action, anchor_state, current_state):
    """Return normalized OSC_POSE [xyz, rotvec, signed gripper].

    The training action contains ``target_position - anchor_position`` and
    ``target_rotation @ anchor_rotation.T``. Recover the absolute target, then
    undo the live controller equation ``Exp(scaled_delta) @ current_rotation``.
    Predictions beyond the OSC input range are clipped just as robosuite does.
    Batched inputs are useful for offline checks; online calls should decode
    one action with a fresh observation after each executed command.
    """
    action = _array(action, 256)
    anchor_state = _array(anchor_state, 8)
    current_state = _array(current_state, 8)
    shape = np.broadcast_shapes(action.shape[:-1], anchor_state.shape[:-1], current_state.shape[:-1])
    action = np.broadcast_to(action, (*shape, 256))
    anchor_state = np.broadcast_to(anchor_state, (*shape, 8))
    current_state = np.broadcast_to(current_state, (*shape, 8))
    # SciPy versions in the benchmark environments require writable buffers.
    anchor_rotation = Rotation.from_rotvec(anchor_state[..., 3:6].reshape(-1, 3).copy()).as_matrix().reshape(*shape, 3, 3)
    current_rotation = Rotation.from_rotvec(current_state[..., 3:6].reshape(-1, 3).copy()).as_matrix().reshape(*shape, 3, 3)
    relative_target_rotation = _rotation_from_columns(action[..., 17:23])
    target_rotation = relative_target_rotation @ anchor_rotation
    delta_rotation = target_rotation @ np.swapaxes(current_rotation, -1, -2)
    result = np.empty((*shape, 7), np.float32)
    delta_position = action[..., 14:17] + anchor_state[..., :3] - current_state[..., :3]
    result[..., :3] = np.clip(delta_position / OSC_OUTPUT_SCALE[:3], -1., 1.)
    delta_rotvec = Rotation.from_matrix(delta_rotation.reshape(-1, 3, 3)).as_rotvec().reshape(*shape, 3)
    result[..., 3:6] = np.clip(delta_rotvec / OSC_OUTPUT_SCALE[3:6], -1., 1.)
    result[..., 6] = 1. - 2. * np.clip(action[..., 32], 0., 1.)
    return result


def validate_controller(controller):
    """Reject runtime OSC configurations that disagree with the training map."""
    expected = dict(input_min=-np.ones(6), input_max=np.ones(6),
                    output_min=-OSC_OUTPUT_SCALE, output_max=OSC_OUTPUT_SCALE)
    for name, value in expected.items():
        actual = np.asarray(getattr(controller, name, None), dtype=np.float64)
        if actual.shape != (6,) or not np.allclose(actual, value, rtol=0, atol=1e-8):
            raise ValueError(f'LIBERO controller {name} disagrees with UAS training: {actual}')
    for name in ('use_delta', 'use_ori'):
        if not getattr(controller, name, False):
            raise ValueError(f'LIBERO controller must enable {name}')
    if getattr(controller, 'impedance_mode', None) != 'fixed' or getattr(controller, 'control_dim', None) != 6:
        raise ValueError('LIBERO requires a fixed-impedance six-dimensional OSC_POSE controller')
    for name in ('position_limits', 'orientation_limits'):
        if getattr(controller, name, None) is not None:
            raise ValueError(f'Unexpected LIBERO controller {name}')
