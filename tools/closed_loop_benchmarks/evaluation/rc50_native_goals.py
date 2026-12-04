"""RC50 OSC command goals, expressed relative to one observed chunk anchor.

The position is the EEF site position; the quaternion is the EEF body
orientation, matching RoboCasa's robot_states. Original OSC input is in the
moving base frame, achieved-goal update mode, with no goal limits/interpolator.
"""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

VERSION = "rc50_native_osc_goal_chunk_anchor_v1"
ACTIVE = [*range(14, 23), 32]
HERE = Path(__file__).resolve().parent


def fk_body_rotation(joints, kinematics=None):
    spec = kinematics or json.loads((HERE / "kinematics.json").read_text())
    joints = np.asarray(joints, np.float64)
    if joints.ndim != 2 or joints.shape[1] != 7 or not np.isfinite(joints).all():
        raise ValueError("Expected finite Panda joint positions [N,7]")
    result = np.broadcast_to(np.eye(3), (len(joints), 3, 3)).copy()
    started = False
    used = []
    for body in spec["chain"]:
        if body["name"] == "robot0_link0":
            started = True
        if not started:
            continue
        q = np.asarray(body["quat"])
        result = result @ Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        for joint in body["joints"]:
            index = spec["joint_names"].index(joint["name"])
            if joint["type"] != 3:
                raise ValueError("Unexpected non-hinge Panda arm joint")
            used.append(index)
            angles = joints[:, index] - joint["qpos0"]
            result = result @ Rotation.from_rotvec(
                angles[:, None] * np.asarray(joint["axis"])).as_matrix()
    if sorted(used) != list(range(7)):
        raise ValueError("Kinematic chain does not cover seven arm joints")
    return result


def recover_base_rotation(states, joints, mobile_yaw):
    """Recover fixed cardinal fixture heading, retaining saved mobile-base yaw.

    RoboCasa fixture placement fixes the root heading; observed FK can have
    substep sensor residuals. Never turn those residuals into a tilted base.
    Fail closed for non-cardinal or inconsistent episodes.
    """
    body = Rotation.from_quat(np.asarray(states)[:, 5:9]).as_matrix()
    estimated = body @ fk_body_rotation(joints).transpose(0, 2, 1)
    headings = np.unwrap(np.arctan2(estimated[:, 1, 0], estimated[:, 0, 0]) - mobile_yaw)
    median = float(np.median(headings))
    heading = round(median / (np.pi / 2)) * (np.pi / 2)
    residual = float(np.max(np.abs(headings - heading)))
    tilt = float(np.max(np.abs(estimated[:, :, 2] - [0, 0, 1])))
    if abs(median - heading) > .002 or residual > .03 or tilt > .03:
        raise ValueError(f"Unverified base heading: median={median}, heading={heading}, "
                         f"max_residual={residual}, tilt={tilt}")
    base = Rotation.from_euler("z", heading + mobile_yaw).as_matrix()
    return base, dict(fixed_heading=heading, median_residual=abs(median-heading),
                      max_observed_fk_yaw_residual=residual, max_observed_fk_tilt=tilt)


def command_goals(states, actions, joints=None, base_rotation=None):
    states, actions = np.asarray(states, np.float64), np.asarray(actions, np.float64)
    if (states.ndim != 2 or states.shape[1] != 9 or
            actions.shape != (len(states), 12) or
            not np.isfinite(states).all() or not np.isfinite(actions).all()):
        raise ValueError("Invalid native RC50 state/action arrays")
    if np.max(np.abs(actions[:, :7])) > 1.00001:
        raise ValueError("Unexpected OSC input range")
    if (not np.allclose(actions[:, 7:11], 0, atol=1e-7) or
            not np.isin(actions[:, 11], [-1., 0.]).all()):
        raise ValueError("This experiment requires the original fixed-base command protocol")
    body = Rotation.from_quat(states[:, 5:9]).as_matrix()
    # Solve the episode's base orientation from measured body orientation and
    # same-observation joint angles. No scene-layout/base-yaw assumptions.
    base = (body @ fk_body_rotation(joints).transpose(0, 2, 1)
            if base_rotation is None else np.asarray(base_rotation, np.float64))
    tilt = np.max(np.abs(base[:, :, 2] - np.array([0., 0., 1.])))
    if tilt > 2e-4:
        raise ValueError(f"Panda kinematics/source convention mismatch: base tilt={tilt}")
    delta = np.clip(actions[:, :6], -1, 1) * np.array([.05]*3 + [.5]*3)
    goal_pos = states[:, 2:5] + np.einsum("nij,nj->ni", base, delta[:, :3])
    delta_world = base @ Rotation.from_rotvec(delta[:, 3:]).as_matrix() @ base.transpose(0, 2, 1)
    goal_body = delta_world @ body
    return goal_pos, goal_body, base


def encode_targets(states, goal_pos, goal_body, commands, anchor, rows):
    """Native command rows t..t+H-1; anchor always observed state[t]."""
    rows = np.asarray(rows, np.int64)
    anchor_rot = Rotation.from_quat(states[anchor, 5:9]).as_matrix()
    rel = goal_body[rows] @ anchor_rot.T
    out = np.zeros((len(rows), 256), np.float32)
    out[:, 14:17] = goal_pos[rows] - states[anchor, 2:5]
    out[:, 17:23] = np.concatenate((rel[:, :, 0], rel[:, :, 1]), axis=1)
    # UAS gripper slots are [0,1] passthrough. This affine command encoding is
    # invertible, including zero/hold -> .5. It is NOT measured openness.
    out[:, 32] = (1 - commands[rows, 6]) / 2
    mask = np.zeros_like(out, dtype=bool)
    mask[:, ACTIVE] = True
    return out, mask


def decode_target(action, anchor_state):
    """Physical (already denormalized) UAS -> absolute world controller goal."""
    a = np.asarray(action, np.float64)
    x, y = a[17:20], a[20:23]
    x = x / max(np.linalg.norm(x), 1e-8)
    y = y - x * (x @ y)
    if np.linalg.norm(y) < 1e-8 or np.linalg.norm(x) < .99:
        raise ValueError("Degenerate predicted rotation6D")
    y /= np.linalg.norm(y)
    rel = np.stack((x, y, np.cross(x, y)), axis=-1)
    return dict(
        eef_position=np.asarray(anchor_state[2:5]) + a[14:17],
        eef_quaternion=Rotation.from_matrix(
            rel @ Rotation.from_quat(anchor_state[5:9]).as_matrix()).as_quat(),
        gripper_command=float(1 - 2 * np.clip(a[32], 0, 1)),
    )


class NativeGoalController:
    """Absolute/world OSC goals; deliberately no trajectory velocity feedforward."""
    def __init__(self, env):
        self.env = env
        self.robot = env.robots[0]
        self.arm = self.robot.part_controllers["right"]
        self.arm.input_type = "absolute"
        self.arm.input_ref_frame = "world"
        if self.arm.impedance_mode != "fixed":
            raise ValueError("Requires fixed-impedance OSC")

    def action(self, target):
        sim = self.env.sim
        body = sim.data.get_body_xmat(self.robot.robot_model.eef_name["right"])
        site = sim.data.site_xmat[self.robot.eef_site_id["right"]].reshape(3, 3)
        body_to_site = body.T @ site
        goal_site = Rotation.from_quat(target["eef_quaternion"]).as_matrix() @ body_to_site
        result = np.zeros(self.env.action_dim)
        result[:3] = target["eef_position"]
        result[3:6] = Rotation.from_matrix(goal_site).as_rotvec()
        result[6] = target["gripper_command"]
        result[-1] = -1
        return result


@lru_cache(maxsize=4)
def episode(identity):
    root = HERE / "targets"
    with np.load(root / (identity + ".npz"), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
