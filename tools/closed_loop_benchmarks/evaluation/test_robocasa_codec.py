import importlib.util
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from evaluation.robocasa_codec import encode_state, decode_targets


def training_geometry():
    from kairos.inference import geometry
    return geometry


def test_state_uses_training_column_rotation_and_panda_openness():
    g = training_geometry()
    quat = Rotation.from_euler('xyz',[.3,-.5,.8]).as_quat()
    state = encode_state([.1,.2,.3],quat,[.02,-.02],[1,2,3,*quat])
    np.testing.assert_allclose(state[17:23],g.rotmat_to_rot6d(g.quat_to_rotmat(quat)),atol=1e-7)
    np.testing.assert_allclose(state[137:144],[1,2,3,*g.rotmat_to_quat(g.quat_to_rotmat(quat))],atol=1e-7)
    assert state[32]==.5
    assert np.count_nonzero(state[23:32])==0


def test_absolute_targets_invert_training_chunk_relative_encoding():
    g = training_geometry()
    rng = np.random.default_rng(12)
    anchor_p = rng.normal(size=3)
    anchor_q = Rotation.random(random_state=rng).as_quat()
    base_p = rng.normal(size=3)
    base_q = Rotation.random(random_state=rng).as_quat()
    target_ps, target_qs, base_ps, base_qs = [], [], [], []
    actions = np.zeros((8,256),np.float32)
    for action in actions:
        p,q = rng.normal(size=3),Rotation.random(random_state=rng).as_quat()
        bp,bq = rng.normal(size=3),Rotation.random(random_state=rng).as_quat()
        dp,dr = g.relative_pose(anchor_p,anchor_q,p,q)
        action[14:17],action[17:23]=dp,g.rotmat_to_rot6d(dr)
        dp,dr = g.relative_pose(base_p,base_q,bp,bq)
        action[137:140],action[140:144]=dp,g.rotmat_to_quat(dr)
        action[32]=.7
        target_ps.append(p);target_qs.append(q);base_ps.append(bp);base_qs.append(bq)
    decoded = decode_targets(actions,anchor_p,anchor_q,np.r_[base_p,base_q])
    for i,target in enumerate(decoded):
        np.testing.assert_allclose(target['eef_position'],target_ps[i],atol=1e-6)
        np.testing.assert_allclose(Rotation.from_quat(target['eef_quaternion']).as_matrix(),
                                   Rotation.from_quat(target_qs[i]).as_matrix(),atol=1e-6)
        np.testing.assert_allclose(target['chassis_pose'][:3],base_ps[i],atol=1e-6)
        np.testing.assert_allclose(Rotation.from_quat(target['chassis_pose'][3:]).as_matrix(),
                                   Rotation.from_quat(base_qs[i]).as_matrix(),atol=1e-6)
