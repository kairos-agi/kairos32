"""Single source of truth for UAS v2's 256 slots (zero-based ranges)."""
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional
import numpy as np

UAS_VERSION = 'uas_v2'
UAS_DIM = 256

@dataclass(frozen=True)
class Slot:
    name: str
    start: int
    end: int
    semantic: str
    state_mode: str = 'absolute'
    action_mode: str = 'absolute'
    dtype: str = 'float32'
    continuous: bool = True

    @property
    def dim(self): return self.end - self.start

SLOT_SPECS = (
    Slot('arm_joint', 0, 14, 'left7 + right7 joint positions/targets'),
    Slot('eef_pose', 14, 32, 'left/right xyz + rot6d', action_mode='delta'),
    Slot('gripper', 32, 34, 'left/right openness, 0 closed 1 open', continuous=False),
    Slot('dex_hand_joint', 34, 82, 'left/right hand joints, left aligned padded'),
    Slot('ego_hand_geometry', 82, 130, 'wrist xyz/rot6d + five fingertip xyz in wrist frame'),
    Slot('waist', 130, 134, 'yaw pitch roll lift', action_mode='delta'),
    Slot('head', 134, 136, 'yaw pitch', action_mode='delta'),
    Slot('chassis', 136, 143, 'xyz + quaternion xyzw in navigation frame', action_mode='delta'),
    Slot('reserved', 143, 256, 'reserved whole-body expansion', state_mode='invalid', action_mode='invalid'),
)
SLOTS = {s.name: s for s in SLOT_SPECS}

@dataclass
class CanonicalFrame:
    """Native-independent absolute observation/target at one timestamp."""
    arm_joint: Optional[np.ndarray] = None
    eef_pose: Optional[np.ndarray] = None       # [2, 7], xyz + quaternion xyzw
    gripper: Optional[np.ndarray] = None        # [2], openness
    dex_hand_joint: Optional[np.ndarray] = None
    ego_hand_geometry: Optional[np.ndarray] = None
    waist: Optional[np.ndarray] = None           # [4]
    head: Optional[np.ndarray] = None            # [2]
    chassis: Optional[np.ndarray] = None         # [7], xyz + quaternion xyzw
    metadata: Dict[str, Any] = field(default_factory=dict)

    def select_arm_control(self, mode):
        """Return a view with exactly one arm controller active.

        Shared end-effector grippers and body modules are retained in both
        views. This prevents state-only arm fields from leaking into actions.
        """
        if mode not in ('joint', 'eef'):
            raise ValueError(f'arm control mode must be joint/eef, got {mode}')
        values = dict(self.__dict__)
        if mode == 'joint': values['eef_pose'] = None
        else: values['arm_joint'] = None
        return CanonicalFrame(**values)

def pack_dex_hands(left=None, right=None):
    """Pack <=24 raw joints per hand with left-aligned padding and a mask."""
    out=np.zeros(48,np.float32); mask=np.zeros(48,bool)
    for offset,value in ((0,left),(24,right)):
        if value is None: continue
        a=np.asarray(value,np.float32).reshape(-1)
        if a.size>24: raise ValueError('dex hand supports at most 24 joints per hand')
        out[offset:offset+a.size]=a; mask[offset:offset+a.size]=True
    return out,mask

def pack_ego_hands(left=None, right=None):
    """Pack each [wrist xyz, wrist xyzw, five wrist-local fingertip xyz]."""
    from .geometry import quat_to_rotmat,rotmat_to_rot6d
    out=np.zeros(48,np.float32); mask=np.zeros(48,bool)
    for offset,value in ((0,left),(24,right)):
        if value is None: continue
        wrist_p,wrist_q,fingertips=value
        tips=np.asarray(fingertips,np.float32).reshape(15)
        out[offset:offset+24]=np.r_[np.asarray(wrist_p).reshape(3),rotmat_to_rot6d(quat_to_rotmat(wrist_q)),tips]
        mask[offset:offset+24]=True
    return out,mask

def _put(out, mask, slot, value, *, dtype=np.float32):
    if value is None: return
    a = np.asarray(value, dtype=dtype).reshape(-1)
    if a.size != slot.dim: raise ValueError(f'{slot.name}: expected {slot.dim}, got {a.size}')
    if not np.isfinite(a).all(): raise ValueError(f'{slot.name}: non-finite value')
    out[slot.start:slot.end] = a; mask[slot.start:slot.end] = True

def active_mask(frame: CanonicalFrame):
    out = np.zeros(UAS_DIM, dtype=bool)
    for name, value in frame.__dict__.items():
        if name in SLOTS and value is not None and name != 'reserved':
            out[SLOTS[name].start:SLOTS[name].end] = True
    return out

def pack_state(frame: CanonicalFrame):
    from .geometry import rotmat_to_rot6d, quat_to_rotmat, rotmat_to_quat
    out = np.zeros(UAS_DIM, np.float32); mask = np.zeros(UAS_DIM, bool)
    _put(out, mask, SLOTS['arm_joint'], frame.arm_joint)
    if frame.eef_pose is not None:
        p = np.asarray(frame.eef_pose, np.float32).reshape(2, 7); e = []
        for row in p: e.extend(row[:3]); e.extend(rotmat_to_rot6d(quat_to_rotmat(row[3:])))
        _put(out, mask, SLOTS['eef_pose'], e)
    _put(out, mask, SLOTS['gripper'], frame.gripper)
    _put(out, mask, SLOTS['dex_hand_joint'], frame.dex_hand_joint)
    _put(out, mask, SLOTS['ego_hand_geometry'], frame.ego_hand_geometry)
    _put(out, mask, SLOTS['waist'], frame.waist); _put(out, mask, SLOTS['head'], frame.head)
    if frame.chassis is not None:
        c = np.asarray(frame.chassis, np.float32).reshape(7); cq=rotmat_to_quat(quat_to_rotmat(c[3:])); _put(out, mask, SLOTS['chassis'], np.r_[c[:3],cq])
    field_masks = frame.metadata.get('field_masks', {})
    for name, field_mask in field_masks.items():
        if name not in SLOTS: raise ValueError(f'unknown field mask: {name}')
        s=SLOTS[name]; fm=np.asarray(field_mask,bool).reshape(-1)
        if fm.size != s.dim: raise ValueError(f'{name} field mask expected {s.dim}, got {fm.size}')
        mask[s.start:s.end] &= fm; out[s.start:s.end][~fm] = 0.0
    return out, mask

def encode_action(target: CanonicalFrame, anchor: CanonicalFrame):
    """Encode a future absolute target relative to the chunk anchor."""
    from .geometry import quat_to_rotmat, relative_pose, rotmat_to_rot6d, rotmat_to_quat
    out, mask = pack_state(target)
    anchor_v, anchor_m = pack_state(anchor)
    for name in ('eef_pose', 'waist', 'head', 'chassis'):
        s = SLOTS[name]; valid = mask[s.start:s.end] & anchor_m[s.start:s.end]
        if not valid.any(): continue
        if name == 'eef_pose':
            t = np.asarray(target.eef_pose).reshape(2,7); a = np.asarray(anchor.eef_pose).reshape(2,7); vals=[]
            for i in range(2):
                dp, dr = relative_pose(a[i,:3], a[i,3:], t[i,:3], t[i,3:])
                vals.extend(dp); vals.extend(rotmat_to_rot6d(dr))
            out[s.start:s.end] = vals
        elif name == 'chassis':
            t=np.asarray(target.chassis); a=np.asarray(anchor.chassis); dp,dr=relative_pose(a[:3],a[3:],t[:3],t[3:]); out[s.start:s.end]=np.r_[dp,rotmat_to_quat(dr)]
        else: out[s.start:s.end] -= anchor_v[s.start:s.end]
    s=SLOTS['ego_hand_geometry']
    if mask[s.start:s.end].any() and anchor_m[s.start:s.end].any():
        from .geometry import rot6d_to_rotmat
        for offset in (s.start,s.start+24):
            valid=mask[offset:offset+24] & anchor_m[offset:offset+24]
            if not valid.any(): continue
            out[offset:offset+3] -= anchor_v[offset:offset+3]
            Rt=rot6d_to_rotmat(out[offset+3:offset+9]); Ra=rot6d_to_rotmat(anchor_v[offset+3:offset+9])
            out[offset+3:offset+9]=rotmat_to_rot6d(Rt@Ra.T)
            # Fingertips remain absolute in wrist-local coordinates.
    # absolute slots remain absolute; reserved slots remain invalid.
    return out.astype(np.float32), mask

def encode_sequence(states, targets, arm_control_mode, action_anchor=None):
    if len(states) != len(targets) or not states:
        raise ValueError('states and targets must be non-empty equal-length sequences')
    states = [v.select_arm_control(arm_control_mode) for v in states]
    targets = [v.select_arm_control(arm_control_mode) for v in targets]
    anchor = states[0] if action_anchor is None else action_anchor.select_arm_control(arm_control_mode)
    sv, sm, av, am = [], [], [], []
    # Control *modules* must be shared by state and action, but temporal
    # validity is not.  In particular AgiBot action streams can start at
    # frame 14 (and contain dropped-frame gaps) while the corresponding
    # proprioceptive state is valid at every observation frame.  Intersecting
    # ``b`` and ``d`` per timestamp would incorrectly erase those valid state
    # observations.  Determine the active module set once from the sequence
    # schema, then retain each stream's own per-frame validity mask.
    state_modules = active_mask(anchor)
    action_modules = active_mask(targets[0])
    shared_modules = state_modules & action_modules
    for state, target in zip(states, targets):
        a, b = pack_state(state); c, d = encode_action(target, anchor)
        a[~shared_modules] = 0; c[~shared_modules] = 0
        b &= shared_modules; d &= shared_modules
        sv.append(a); sm.append(b); av.append(c); am.append(d)
    batch = UASBatch(np.asarray(sv,np.float32), np.asarray(av,np.float32), np.asarray(sm,bool), np.asarray(am,bool), {'arm_control_mode':arm_control_mode})
    validate_uas(batch.states,batch.states_mask,name='states'); validate_uas(batch.actions,batch.actions_mask,name='actions')
    return batch

def validate_uas(values, mask, *, name='values'):
    a=np.asarray(values); m=np.asarray(mask, bool)
    if a.shape[-1] != UAS_DIM or m.shape != a.shape: raise ValueError(f'{name}: expected [...,256] and equal mask')
    if not np.isfinite(a[m]).all(): raise ValueError(f'{name}: active values contain NaN/Inf')
    if np.any(m[..., SLOTS['reserved'].start:SLOTS['reserved'].end]): raise ValueError(f'{name}: reserved slots must be masked')
    return a.astype(np.float32, copy=False), m

@dataclass
class UASBatch:
    states: np.ndarray
    actions: np.ndarray
    states_mask: np.ndarray
    actions_mask: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
