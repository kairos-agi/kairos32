import random
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from evaluation.robocasa_alignment import canonical_training_quaternion, seed_episode, PoseTrajectoryTracker
from evaluation.test_robocasa_codec import training_geometry
from evaluation.robocasa_alignment import future_world_pose


def test_canonicalization_matches_training_at_half_turn_and_random_rotations():
    geometry=training_geometry()
    rng=np.random.default_rng(44)
    values=list(Rotation.random(500,random_state=rng).as_quat())
    # Include exact half-turns, signed zero, tiny w, diagonal ties and scaled inputs.
    for axis in [[1,0,0],[0,-1,1e-7],[1,1,0],[1,-1,1]]:
        for w in [0.,-0.,1e-12,-1e-12]:
            values.append(np.r_[axis,w])
            values.append(-np.r_[axis,w])
    for q in values:
        np.testing.assert_array_equal(canonical_training_quaternion(q),
            geometry.rotmat_to_quat(geometry.quat_to_rotmat(q)))


def test_seed_restores_both_rngs():
    seed_episode(14);a=(random.random(),np.random.normal(size=5))
    seed_episode(14);b=(random.random(),np.random.normal(size=5))
    assert a[0]==b[0]
    np.testing.assert_array_equal(a[1],b[1])


def test_tracking_hold_feedforward_and_bounds():
    arm=SimpleNamespace(kp=np.full(6,150.),kd=np.full(6,2*np.sqrt(150)),
        output_min=np.array([-.05]*3+[-.5]*3),output_max=np.array([.05]*3+[.5]*3))
    tracker=PoseTrajectoryTracker(arm,.05)
    pos,rot=tracker.target(np.zeros(3),np.zeros(3),np.zeros(3),np.eye(3))
    np.testing.assert_array_equal(pos,np.zeros(3))
    np.testing.assert_array_equal(rot,np.zeros(3))
    pos,_=tracker.target([0,0,.001],np.zeros(3),np.zeros(3),np.eye(3))
    assert abs(pos[2]-(.001+arm.kd[2]/arm.kp[2]*.02))<1e-12
    pos,rot=tracker.target([1,2,3],[.1,.2,.3],np.zeros(3),np.eye(3))
    assert np.max(np.abs(pos-[1,2,3]))<=.050000001
    assert np.isfinite(rot).all()


def test_future_relative_pose_follows_translated_rotated_base():
    target=dict(chassis_pose=np.r_[[2,3,0],Rotation.from_euler('z',90,degrees=True).as_quat()],
        eef_position=np.array([1,0,1]),eef_quaternion=np.array([0,0,0,1]))
    position,rotation=future_world_pose(target)
    np.testing.assert_allclose(position,[2,4,1],atol=1e-12)
    np.testing.assert_allclose(rotation.apply([1,0,0]),[0,1,0],atol=1e-12)


def test_feedforward_does_not_double_count_moving_controller_base():
    arm=SimpleNamespace(kp=np.full(6,150.),kd=np.full(6,2*np.sqrt(150)),
        output_min=np.array([-.05]*3+[-.5]*3),output_max=np.array([.05]*3+[.5]*3))
    tracker=PoseTrajectoryTracker(arm,.05)
    tracker.target([0,0,0],[0,0,0],[0,0,0],np.eye(3))
    p,_=tracker.target([.001,0,0],[0,0,0],[0,0,0],np.eye(3),[.02,0,0,0,0,0])
    np.testing.assert_allclose(p,[.001,0,0],atol=1e-12)


def test_aligned_scheduler_rejects_old_result(tmp_path):
    import json
    import pytest
    from evaluation.watch_suite import valid, EVALUATION_PROTOCOL, PROMPT_CONTRACT
    output=tmp_path/'episode.jsonl'
    checkpoint=tmp_path/'step-20000-ema.safetensors'
    job=dict(benchmark='robocasa50',runner='robocasa50_aligned',args=['--episode-offset','0'])
    row=dict(checkpoint=str(checkpoint),benchmark='robocasa50',episode=0,policy_calls=1,success=False, denoising_steps=5, evaluation_protocol=EVALUATION_PROTOCOL, prompt_contract=PROMPT_CONTRACT)
    output.write_text(json.dumps(row)+'\n')
    with pytest.raises(AssertionError,match='Pre-fix result'):valid(output,job,checkpoint)
    row['alignment_version']='robocasa_alignment_v4'
    output.write_text(json.dumps(row)+'\n')
    assert valid(output,job,checkpoint)
