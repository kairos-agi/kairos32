"""Whole-body UAS, revision 2026-09-10. Indices below are zero-based.

EEF/Ego absolute input poses must already be in the fixed anchor camera C_t.
SMPL inputs are world root poses and pelvis-local non-root joint positions.
SMPL root state stays absolute while its action is re-anchored to the chunk
start; ``smpl_world_to_camera`` re-expresses the root in that camera first.
"""
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Optional
import numpy as np
from ..uas_v2.schema import Slot, UASBatch, pack_dex_hands, pack_ego_hands
from ..uas_v2.geometry import (
    quat_to_rotmat, rotmat_to_quat, rotmat_to_rot6d, rot6d_to_rotmat,
)

UAS_VERSION = 'uas_wholebody_20260910'
UAS_DIM = 256
SLOT_SPECS = (
    Slot('arm_joint', 0, 14, 'left7 + right7 absolute joint positions/targets'),
    Slot('eef_pose', 14, 32, 'each xyz + column-major rot6d in C_t', action_mode='delta'),
    Slot('gripper', 32, 34, 'left/right openness: 0 closed, 1 open', continuous=False),
    Slot('dex_hand_joint', 34, 82, 'left/right raw joints, <=24 each, left aligned'),
    Slot('ego_hand_geometry', 82, 130, 'each wrist xyz/rot6d + 5 wrist-local xyz tips', action_mode='wrist_delta_tips_absolute'),
    Slot('waist', 130, 135, 'yaw pitch roll auxiliary0 auxiliary1', action_mode='delta'),
    Slot('head', 135, 137, 'yaw pitch', action_mode='delta'),
    Slot('chassis', 137, 144, 'navigation xyz + quaternion xyzw', action_mode='delta'),
    Slot('torso', 144, 150, 'dataset-declared six channels', state_mode='dataset_defined', action_mode='dataset_defined'),
    Slot('leg_joint', 150, 162, 'left6 + right6 absolute joint positions/targets'),
    Slot('smpl_pelvis_transl', 162, 165, 'pelvis xyz meters, camera frame when extrinsics are supplied else world', action_mode='delta'),
    Slot('smpl_pelvis', 165, 169, 'pelvis quaternion wxyz, camera frame when extrinsics are supplied else world', action_mode='delta'),
    Slot('smpl_joint_position', 169, 238, 'SMPL joints 1..23 pelvis-local xyz meters'),
    Slot('reserved', 238, 256, 'reserved', state_mode='invalid', action_mode='invalid'),
)
SLOTS = {slot.name: slot for slot in SLOT_SPECS}
SMPL_JOINT_NAMES = (
    'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2',
    'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot', 'neck',
    'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand',
)


def dimension_names():
    """One stable semantic label per scalar; unnamed joints retain raw order."""
    sides = ('left', 'right')
    rot6d = ('R00','R10','R20','R01','R11','R21')
    names = [f'arm_joint.{s}.j{i+1}' for s in sides for i in range(7)]
    names += [f'eef_pose.{s}.{c}' for s in sides for c in ('x','y','z',*rot6d)]
    names += [f'gripper.{s}.openness' for s in sides]
    names += [f'dex_hand_joint.{s}.raw_{i}' for s in sides for i in range(24)]
    for s in sides:
        names += [f'ego_hand_geometry.{s}.wrist.{c}' for c in ('x','y','z',*rot6d)]
        names += [f'ego_hand_geometry.{s}.{finger}.wrist_local_{c}'
                  for finger in ('thumb','index','middle','ring','little') for c in ('x','y','z')]
    names += ['waist.'+c for c in ('yaw','pitch','roll','auxiliary0','auxiliary1')]
    names += ['head.yaw','head.pitch']
    names += ['chassis.'+c for c in ('x','y','z','qx','qy','qz','qw')]
    names += [f'torso.dataset_defined_{i}' for i in range(6)]
    names += [f'leg_joint.{s}.raw_{i}' for s in sides for i in range(6)]
    names += ['smpl_pelvis_transl.'+c for c in ('x','y','z')]
    names += ['smpl_pelvis.'+c for c in ('qw','qx','qy','qz')]
    names += [f'smpl_joint_position.{j}.pelvis_local_{c}' for j in SMPL_JOINT_NAMES for c in ('x','y','z')]
    names += [f'reserved.{i}' for i in range(18)]
    assert len(names) == UAS_DIM and len(set(names)) == UAS_DIM
    return tuple(names)


DIMENSION_NAMES = dimension_names()


@dataclass
class CanonicalFrame:
    arm_joint: Optional[np.ndarray] = None
    eef_pose: Optional[np.ndarray] = None  # [2,7], xyz + xyzw, already in C_t
    gripper: Optional[np.ndarray] = None
    dex_hand_joint: Optional[np.ndarray] = None
    ego_hand_geometry: Optional[np.ndarray] = None  # [48], packed rot6d
    waist: Optional[np.ndarray] = None  # [5], mask absent auxiliary DoFs
    head: Optional[np.ndarray] = None
    chassis: Optional[np.ndarray] = None  # [7], navigation xyz + xyzw
    torso: Optional[np.ndarray] = None  # already encoded per dataset contract
    leg_joint: Optional[np.ndarray] = None
    smpl_pelvis_transl: Optional[np.ndarray] = None  # absolute world xyz input
    smpl_pelvis: Optional[np.ndarray] = None  # absolute world wxyz input
    smpl_joint_position: Optional[np.ndarray] = None  # [23,3] pelvis-local
    smpl_world_to_camera: Optional[np.ndarray] = None  # [4,4] T_cam<-world for the root
    metadata: Dict[str, Any] = field(default_factory=dict)

    def select_arm_control(self, mode):
        if mode not in ('joint', 'eef'):
            raise ValueError(f'unknown arm_control_mode: {mode}')
        return replace(self, **({'eef_pose': None} if mode == 'joint' else {'arm_joint': None}))


def _rotation(q, order='xyzw'):
    q = np.asarray(q, np.float64).reshape(4)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('active quaternion must be finite and nonzero')
    return quat_to_rotmat(q, order=order)


def _quaternion(R, order='xyzw'):
    q = rotmat_to_quat(R)
    # Deterministic sign also at exactly 180 degrees (w == 0).
    wxyz = q[[3, 0, 1, 2]]
    for value in wxyz:
        if abs(value) > 1e-7:
            if value < 0:
                wxyz = -wxyz
            break
    return wxyz if order == 'wxyz' else wxyz[[1, 2, 3, 0]]


def _smpl_root_to_camera(frame):
    """Re-express the SMPL root in the camera frame given ``T_cam<-world``."""
    extrinsic = frame.smpl_world_to_camera
    if extrinsic is None:
        return frame
    if frame.smpl_pelvis is None and frame.smpl_pelvis_transl is None:
        raise ValueError('smpl_world_to_camera supplied without an SMPL root')
    T = np.asarray(extrinsic, np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('smpl_world_to_camera must be a finite 4x4 matrix')
    R, t = T[:3, :3], T[:3, 3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or np.linalg.det(R) <= 0:
        raise ValueError('smpl_world_to_camera rotation must be right-handed orthonormal')
    field_masks = frame.metadata.get('field_masks', {})
    updates = {'smpl_world_to_camera': None}
    for name in ('smpl_pelvis_transl', 'smpl_pelvis'):
        raw = getattr(frame, name)
        if raw is None:
            continue
        # The transform mixes every component, so partial validity is undefined.
        if not np.asarray(field_masks.get(name, True), bool).all():
            raise ValueError(f'{name}: camera transform requires all components valid')
        if name == 'smpl_pelvis_transl':
            updates[name] = R @ np.asarray(raw, np.float64).reshape(3) + t
        else:
            updates[name] = _quaternion(R @ _rotation(raw, 'wxyz'), 'wxyz')
    return replace(frame, **updates)


def _pack_absolute(frame):
    frame = _smpl_root_to_camera(frame)
    values = np.zeros(UAS_DIM, np.float32)
    mask = np.zeros(UAS_DIM, bool)
    for slot in SLOT_SPECS[:-1]:
        raw = getattr(frame, slot.name)
        if raw is None:
            continue
        fm = np.asarray(frame.metadata.get('field_masks', {}).get(slot.name, np.ones(slot.dim)), bool).reshape(-1)
        if fm.size != slot.dim:
            raise ValueError(f'{slot.name}: invalid field mask length {fm.size}')
        if slot.name == 'eef_pose':
            poses = np.asarray(raw).reshape(2, 7)
            out = np.zeros(18, np.float32)
            for side, pose in enumerate(poses):
                off = side * 9
                out[off:off+3] = pose[:3]
                if fm[off+3:off+9].any():
                    if not fm[off+3:off+9].all():
                        raise ValueError('rot6d validity must cover all six components')
                    out[off+3:off+9] = rotmat_to_rot6d(_rotation(pose[3:]))
        elif slot.name in ('chassis', 'smpl_pelvis'):
            out = np.asarray(raw, np.float32).reshape(slot.dim).copy()
            qs = slice(3, 7) if slot.name == 'chassis' else slice(0, 4)
            if fm[qs].any():
                if not fm[qs].all():
                    raise ValueError('quaternion validity must cover all four components')
                order = 'xyzw' if slot.name == 'chassis' else 'wxyz'
                out[qs] = _quaternion(_rotation(out[qs], order), order)
        elif slot.name == 'ego_hand_geometry':
            out = np.asarray(raw, np.float32).reshape(slot.dim).copy()
            for start in (3, 27):
                rs = slice(start, start+6)
                if not fm[rs].any():
                    continue
                if not fm[rs].all():
                    raise ValueError('Ego wrist rot6d validity must cover all six components')
                first, second = out[rs][:3], out[rs][3:]
                if (not np.isfinite(out[rs]).all() or np.linalg.norm(first) < 1e-8
                        or np.linalg.norm(np.cross(first, second)) < 1e-8):
                    raise ValueError('Ego wrist rot6d must contain two finite independent columns')
                out[rs] = rotmat_to_rot6d(rot6d_to_rotmat(out[rs]))
        else:
            out = np.asarray(raw, np.float32).reshape(-1)
        if out.size != slot.dim or not np.isfinite(out[fm]).all():
            raise ValueError(f'{slot.name}: expected {slot.dim} finite active values')
        if slot.name == 'torso':
            contract = frame.metadata.get('torso_contract')
            if not isinstance(contract, dict) or not all(contract.get(k) for k in ('state', 'action', 'units', 'frame')):
                raise ValueError('torso requires dataset-specific state/action/units/frame contract')
        values[slot.start:slot.end] = np.where(fm, out, 0)
        mask[slot.start:slot.end] = fm
    unknown = set(frame.metadata.get('field_masks', {})) - set(SLOTS)
    if unknown:
        raise ValueError(f'unknown field masks: {unknown}')
    return values, mask


def _relative(values, mask, anchor_v, anchor_m, name):
    slot = SLOTS[name]
    sl = slice(slot.start, slot.end)
    mask[sl] &= anchor_m[sl]
    if name in ('waist', 'head', 'smpl_pelvis_transl'):
        values[sl] -= anchor_v[sl]
    elif name in ('eef_pose', 'ego_hand_geometry'):
        stride = 9 if name == 'eef_pose' else 24
        for off in (slot.start, slot.start + stride):
            values[off:off+3] -= anchor_v[off:off+3]
            if mask[off+3:off+9].all():
                Rt = rot6d_to_rotmat(values[off+3:off+9].copy())
                Ra = rot6d_to_rotmat(anchor_v[off+3:off+9].copy())
                values[off+3:off+9] = rotmat_to_rot6d(Rt @ Ra.T)
    elif name == 'chassis':
        values[slot.start:slot.start+3] -= anchor_v[slot.start:slot.start+3]
        if mask[slot.start+3:slot.end].all():
            values[slot.start+3:slot.end] = _quaternion(
                _rotation(values[slot.start+3:slot.end]) @ _rotation(anchor_v[slot.start+3:slot.end]).T)
    elif name == 'smpl_pelvis' and mask[sl].all():
        values[sl] = _quaternion(_rotation(values[sl], 'wxyz') @ _rotation(anchor_v[sl], 'wxyz').T, 'wxyz')
    values[~mask] = 0


def pack_state(frame):
    """Every module keeps its per-timestep absolute value, SMPL root included."""
    return _pack_absolute(frame)


def encode_action(target, anchor):
    out, mask = _pack_absolute(target)
    av, am = _pack_absolute(anchor)
    for name in ('eef_pose', 'waist', 'head', 'chassis', 'smpl_pelvis_transl', 'smpl_pelvis'):
        _relative(out, mask, av, am, name)
    # Only the wrist, not fingertip geometry, depends on the anchor.
    tips_mask = mask[82:130].copy()
    _relative(out, mask, av, am, 'ego_hand_geometry')
    raw, _ = _pack_absolute(target)
    for start in (91, 115):
        mask[start:start+15] = tips_mask[start-82:start-82+15]
        out[start:start+15] = raw[start:start+15]
    out[~mask] = 0
    return out, mask


def encode_sequence(states, targets, arm_control_mode, action_anchor=None):
    if len(states) != len(targets) or not len(states):
        raise ValueError('nonempty equal-length state/target sequences required')
    states = [f.select_arm_control(arm_control_mode) for f in states]
    targets = [f.select_arm_control(arm_control_mode) for f in targets]
    anchor = (action_anchor or states[0]).select_arm_control(arm_control_mode)
    # Dataset capabilities are intersected by dimension across streams, while
    # per-frame dropped observations retain independent validity.
    state_cap = np.logical_or.reduce([_pack_absolute(f)[1] for f in states])
    action_cap = np.logical_or.reduce([_pack_absolute(f)[1] for f in targets])
    shared = state_cap & action_cap
    sv, av, sm, am = [], [], [], []
    for state, target in zip(states, targets):
        s, ms = pack_state(state)
        a, ma = encode_action(target, anchor)
        ms &= shared; ma &= shared
        s[~ms] = 0; a[~ma] = 0
        sv.append(s); av.append(a); sm.append(ms); am.append(ma)
    batch = UASBatch(np.asarray(sv), np.asarray(av), np.asarray(sm), np.asarray(am),
                     {'uas_version': UAS_VERSION, 'arm_control_mode': arm_control_mode})
    validate_uas(batch.states, batch.states_mask)
    validate_uas(batch.actions, batch.actions_mask)
    return batch


def validate_uas(values, mask, *, name='values'):
    v, m = np.asarray(values), np.asarray(mask, bool)
    if v.shape != m.shape or v.shape[-1] != UAS_DIM:
        raise ValueError(f'{name}: expected [...,256] values and equal-shaped mask')
    if not np.isfinite(v[m]).all() or m[..., 238:].any():
        raise ValueError(f'{name}: nonfinite active value or active reserved slot')
    if np.any(v[~m] != 0):
        raise ValueError(f'{name}: masked values must be zero')
    return v.astype(np.float32, copy=False), m
