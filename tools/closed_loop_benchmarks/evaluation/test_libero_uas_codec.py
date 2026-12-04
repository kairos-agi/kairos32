"""Numerical inverse checks against the actual training mapper source.

The mapper's registry/data-loader imports require the full training stack.
Load its pure numeric functions from its AST so this test exercises that
source directly without stubbing or importing training or GPU modules.
"""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from .libero_uas_codec import (ACTIVE, OSC_OUTPUT_SCALE, decode_action,
                                   encode_state, state_from_observation, validate_controller,
                                   CONTRACT, GRIPPER_CONTRACT)
except ImportError:
    from libero_uas_codec import (ACTIVE, OSC_OUTPUT_SCALE, decode_action,
                                  encode_state, state_from_observation, validate_controller,
                                  CONTRACT, GRIPPER_CONTRACT)


def training_functions(path=None):
    path = Path(__file__).with_name('assets') / 'libero_mapper_reference.py'
    tree = ast.parse(path.read_text(), filename=str(path))
    names = {'ACTIVE', 'OSC_OUTPUT_SCALE', 'rot6d', 'action_gripper_open01', 'encode_window'}
    body = [node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in names)
            or (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in names for target in node.targets))]
    namespace = dict(np=np, Rotation=Rotation, UAS_VERSION='uas_wholebody_20260910')
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


class LiberoUASCodecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = training_functions()

    def test_actual_mapper_inverse_with_noncommuting_orientations(self):
        rng = np.random.default_rng(3921)
        states = rng.normal(size=(97, 8)).astype(np.float32)
        states[:, :3] *= .1
        states[:, 6:] *= .03
        actions = rng.uniform(-1, 1, (97, 7)).astype(np.float32)
        mapped = self.training['encode_window'](states, actions)
        np.testing.assert_allclose(encode_state(states), mapped['robot_state'], atol=2e-7)
        commands = decode_action(mapped['robot_action'], states[0], states)
        np.testing.assert_allclose(commands, actions, atol=4e-6)
        np.testing.assert_array_equal(np.flatnonzero(mapped['robot_action_mask'][0]), ACTIVE)

    def test_each_command_uses_fresh_observation_but_same_chunk_anchor(self):
        states = np.array([[.3, -.2, .5, .2, -.4, .6, .02, -.02],
                           [.34, -.24, .48, -.1, .3, .4, .04, -.04]], np.float32)
        actions = np.array([[.4, -.1, .2, .3, -.4, .2, -1],
                            [.2, -.3, -.4, -.4, .2, .1, 1]], np.float32)
        mapped = self.training['encode_window'](states, actions)
        for index in range(len(states)):
            command = decode_action(mapped['robot_action'][index], states[0], states[index])
            np.testing.assert_allclose(command, actions[index], atol=1e-6)
        wrong = decode_action(mapped['robot_action'][1], states[0], states[0])
        self.assertFalse(np.allclose(wrong, actions[1]))

    def test_live_tracking_error_is_corrected_in_controller_coordinates(self):
        state = np.array([[.4, .1, .3, .4, -.3, .1, .02, -.02]], np.float32)
        actions = np.array([[.2, -.4, .1, -.2, .1, .3, -1]], np.float32)
        mapped = self.training['encode_window'](state, actions)
        current = state[0].copy()
        current[:3] += [.001, -.002, .003]
        current[3:6] += [.01, -.02, .01]
        command = decode_action(mapped['robot_action'][0], state[0], current)
        live_R = Rotation.from_rotvec(current[3:6]).as_matrix()
        resulting_R = Rotation.from_rotvec(command[3:6] * OSC_OUTPUT_SCALE[3:]).as_matrix() @ live_R
        expected_R = Rotation.from_rotvec(actions[0, 3:6] * OSC_OUTPUT_SCALE[3:]).as_matrix() @ Rotation.from_rotvec(state[0, 3:6]).as_matrix()
        np.testing.assert_allclose(resulting_R, expected_R, atol=1e-6)
        np.testing.assert_allclose(current[:3] + command[:3] * OSC_OUTPUT_SCALE[:3],
                                   state[0, :3] + actions[0, :3] * OSC_OUTPUT_SCALE[:3], atol=1e-7)

    def test_training_osc_clipping_and_openness_direction(self):
        states = np.zeros((3, 8), np.float32)
        states[:, 6] = [-.04, .02, .08]
        actions = np.full((3, 7), 2., np.float32)
        actions[:, 6] = [-1, 0, 1]
        mapped = self.training['encode_window'](states, actions)
        np.testing.assert_allclose(decode_action(mapped['robot_action'], states[0], states)[:, :6], 1., atol=1e-6)
        np.testing.assert_allclose(decode_action(mapped['robot_action'], states[0], states)[:, 6], [-1, 0, 1])
        np.testing.assert_allclose(encode_state(states)[:, 32], [1, .5, 1])
        self.assertFalse(encode_state(states)[:, 33].any())

    def test_observation_quaternion_is_xyzw_and_first_finger_is_used(self):
        rotvec = np.array([.23, -.51, .72])
        observation = dict(robot0_eef_pos=np.array([.2, .4, .5]),
                           robot0_eef_quat=Rotation.from_rotvec(rotvec).as_quat(),
                           robot0_gripper_qpos=np.array([-.03, .01]))
        state = state_from_observation(observation)
        np.testing.assert_allclose(state[3:6], rotvec, atol=1e-7)
        np.testing.assert_allclose(encode_state(state)[32], .75, atol=1e-7)

    def test_invalid_actions_and_degenerate_rotations_fail(self):
        state = np.zeros(8)
        with self.assertRaises(ValueError):
            decode_action(np.zeros(256), state, state)
        bad = np.zeros(256)
        bad[17:23] = [1, 0, 0, 2, 0, 0]
        with self.assertRaises(ValueError):
            decode_action(bad, state, state)
        bad[14] = np.nan
        with self.assertRaises(ValueError):
            decode_action(bad, state, state)

    def test_controller_scale_and_mode_are_verified(self):
        controller = SimpleNamespace(input_min=-np.ones(6), input_max=np.ones(6),
            output_min=-OSC_OUTPUT_SCALE, output_max=OSC_OUTPUT_SCALE,
            use_delta=True, use_ori=True, impedance_mode='fixed', control_dim=6,
            position_limits=None, orientation_limits=None)
        validate_controller(controller)
        controller.output_max = OSC_OUTPUT_SCALE * 2
        with self.assertRaises(ValueError):
            validate_controller(controller)

    def test_runner_chunk_tracks_observation_and_exits_on_success(self):
        path = Path(__file__).with_name('run_libero.py')
        functions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
                     and n.name in ('execute_chunk', 'validate_service_contract')]
        scope = dict(np=np, state_from_observation=state_from_observation, decode_action=decode_action,
                     CONTRACT=CONTRACT, GRIPPER_CONTRACT=GRIPPER_CONTRACT)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), scope)
        states = np.array([[.3, .1, .5, .2, -.4, .6, .02, -.02],
                           [.32, .08, .48, -.1, .3, .4, .04, -.04],
                           [.35, .09, .47, .3, .2, -.4, .03, -.03]], np.float32)
        commands = np.array([[.1, -.1, .2, .3, -.4, .2, -1],
                             [.2, -.3, -.4, -.4, .2, .1, 1],
                             [.3, .1, -.1, .1, .2, -.3, 1]], np.float32)
        mapped = self.training['encode_window'](states, commands)['robot_action']
        def observation(state):
            return dict(robot0_eef_pos=state[:3],
                        robot0_eef_quat=Rotation.from_rotvec(state[3:6]).as_quat(),
                        robot0_gripper_qpos=state[6:])
        class Environment:
            received = []
            def step(self, command):
                self.received.append(command)
                return observation(states[len(self.received)]), 0, False, {}
            def check_success(self):
                return len(self.received) == 2
        env = Environment()
        _, used, success, done = scope['execute_chunk'](env, mapped, states[0], observation(states[0]), 3)
        self.assertEqual(used, 2)
        self.assertTrue(success)
        self.assertFalse(done)
        np.testing.assert_allclose(env.received, commands[:2], atol=2e-6)
        scope['validate_service_contract']({'libero_contract':dict(
            action=CONTRACT, gripper=GRIPPER_CONTRACT, rot6d='column_major')})
        with self.assertRaises(ValueError):
            scope['validate_service_contract']({'libero_contract':dict(
                action=CONTRACT, gripper='native_signed', rot6d='column_major')})


if __name__ == '__main__':
    unittest.main()
