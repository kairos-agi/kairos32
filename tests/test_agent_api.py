# SPDX-License-Identifier: Apache-2.0
"""CPU check of the agent interface with a stand-in policy and robot: HTTP service + client round trip,
the observe -> propose -> execute loop, the stale-observation guard and every error path.
Run from the repository root: python tests/test_agent_api.py"""
import json
import struct
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kairos.agent.client import KairosClient, LocalWam  # noqa: E402
from kairos.agent.protocol import PROTOCOL  # noqa: E402
from kairos.agent.server import WamService, describe, serve  # noqa: E402
from kairos.agent.tools import KairosAgentTools, RobotRejected, TOOL_SCHEMAS, openai_tools  # noqa: E402

H = 8
EMB = dict(name='toy_arm', cameras=['observation.images.top', 'observation.images.wrist'], arm_control_mode='joint',
           state={'arm_joint.left': ('observation.state', range(0, 6)), 'gripper.left': ('observation.state', [6])},
           action={'arm_joint.left': ('action', [0, 1, 2, 3, 4, 5]), 'gripper.left': ('action', [7])},
           gripper=dict(closed=0.0, open=1.0))


class FakePolicy:
    embs, horizon, native_fps, steps, width, height = {'toy_arm': EMB}, H, 30.0, 5, 448, 256
    switches = dict(co_denoise=dict(enabled=True))
    calls = []

    def predict(self, images, state, prompt, seed=0):
        for cam in EMB['cameras']:
            if cam not in images:
                raise KeyError(f'missing camera {cam!r}')
        assert images['observation.images.top'].shape == (48, 64, 3)
        q = np.asarray(state['observation.state'], np.float32)
        self.calls.append(prompt)
        joints = q[:6] + 0.01 * (seed + 1) * np.arange(1, H + 1)[:, None]
        grip = np.full((H, 1), 0.5, np.float32)
        action = np.full((H, 8), np.nan, np.float32)      # column index 6 is unmapped -> NaN / null
        action[:, :6], action[:, 7:] = joints, grip
        return dict(fields={'arm_joint.left': joints, 'gripper.left': grip}, columns={'action': action})


class FakeRobot:
    def __init__(self):
        self.q, self.executed, self.fail = np.zeros(7, np.float32), [], None

    def observe(self):
        rgb = np.full((48, 64, 3), 100, np.uint8)
        return dict(images={'observation.images.top': rgb, 'observation.images.wrist': rgb},
                    state={'observation.state': self.q.copy()})

    def execute(self, chunk):
        if self.fail == 'reject':
            raise RobotRejected('joint limit')
        if self.fail == 'crash':
            raise ConnectionError('controller link lost')
        a = chunk['actions']['action']
        assert a.shape == (chunk['steps'], 8) and np.isnan(a[:, 6]).all()
        self.q[:6] = a[-1, :6]
        self.executed.append(chunk['steps'])
        return dict(confirmed_rows=chunk['steps'], episode_done=False)


def tiny_checkpoint(d):
    header = json.dumps({'__metadata__': {'format': 'pt'}}).encode()
    p = Path(d) / 'step-100-ema.safetensors'
    p.write_bytes(struct.pack('<Q', len(header)) + header)
    return str(p)


def jsonable(x):
    json.dumps(x, allow_nan=False)
    return x


def main():
    with tempfile.TemporaryDirectory() as d:
        ckpt = tiny_checkpoint(d)
        policy = FakePolicy()
        health = describe(policy, ckpt, 'configs/posttrain/my_robot.py')
        assert health['protocol'] == PROTOCOL and health['embodiments'][0]['action'] == {'action': 8}
        assert health['embodiments'][0]['state'] == {'observation.state': 7}

        # HTTP service on a free local port, driven through the client
        httpd = serve(WamService(policy, health), '127.0.0.1', 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        client = KairosClient(f'http://127.0.0.1:{httpd.server_address[1]}')
        try:
            assert client.health()['model']['checkpoint'] == 'step-100-ema.safetensors'
            robot = FakeRobot()
            obs = robot.observe()
            out = client.predict(obs['images'], obs['state'], 'pick up the cube')
            assert out['actions']['action'].shape == (H, 8) and np.isnan(out['actions']['action'][:, 6]).all()
            for bad, code in (({'instruction': ''}, 'invalid_argument'),):
                try:
                    client._call('/predict', dict(bad, images={}, state={}))
                    raise AssertionError('expected an error')
                except Exception as e:  # noqa: BLE001
                    assert getattr(e, 'code', None) == code, e
            try:   # a missing camera is a 400 from the policy
                client.predict({'observation.images.top': obs['images']['observation.images.top']}, obs['state'], 'x')
                raise AssertionError('expected an error')
            except Exception as e:  # noqa: BLE001
                assert getattr(e, 'code', None) == 'invalid_argument', e

            # the agent loop over HTTP
            tools = KairosAgentTools(client, robot)
            st = jsonable(tools.call('get_wam_status', {}))
            assert st['success'] and st['ready'] and st['horizon'] == H
            o1 = jsonable(tools.call('observe_robot', {'include_images': True}))
            assert o1['success'] and o1['observation_id'] == 'obs-0001' and set(o1['images']) == set(EMB['cameras'])
            g1 = jsonable(tools.call('propose_wam_actions', {'observation_id': o1['observation_id'],
                                                              'instruction': 'lift the left hand'}))
            assert g1['success'] and g1['shape'] == {'action': [H, 8]} and g1['action_sent'] is False
            assert g1['preview']['action'][0][6] is None          # unmapped column index -> null
            e1 = jsonable(tools.call('execute_chunk', {'observation_id': o1['observation_id'],
                                                       'goal_id': g1['goal_id'], 'steps': 3}))
            assert e1['success'] and e1['confirmed_rows'] == 3 and e1['action_sent'] is True
            assert e1['observation_id'] == 'obs-0002' and robot.executed == [3]
            # the old goal is bound to the old observation
            stale = tools.execute_chunk(o1['observation_id'], g1['goal_id'], 2)
            assert stale['code'] == 'stale_observation' and stale['action_sent'] is False
            # a new instruction of another granularity on the new observation
            g2 = tools.propose_wam_actions(e1['observation_id'], 'put the cube in the box', seed=1)
            assert g2['success'] and policy.calls[-1] == 'put the cube in the box'
            assert tools.execute_chunk(e1['observation_id'], g2['goal_id'], H + 1)['code'] == 'invalid_argument'
            assert tools.execute_chunk(e1['observation_id'], 'goal-9999', 1)['code'] == 'unknown_goal'
            assert tools.propose_wam_actions('obs-9999', 'x')['code'] == 'invalid_argument'
            assert tools.propose_wam_actions(e1['observation_id'], '  ')['code'] == 'invalid_argument'
            assert tools.call('fly', {})['code'] == 'invalid_argument'
            assert tools.call('execute_chunk', {'goal_id': 'x'})['code'] == 'invalid_argument'
            robot.fail = 'reject'
            r = tools.execute_chunk(e1['observation_id'], g2['goal_id'], 2)
            assert r['code'] == 'robot_error' and r['action_sent'] is False and not tools.halted
            robot.fail = 'crash'
            r = jsonable(tools.execute_chunk(e1['observation_id'], g2['goal_id'], 2))
            assert r['code'] == 'execution_unknown' and r['action_sent'] is None and tools.halted
            assert tools.execute_chunk(e1['observation_id'], g2['goal_id'], 1)['code'] == 'halted'
        finally:
            httpd.shutdown()
        # service down -> wam_unavailable
        down = KairosAgentTools(KairosClient(f'http://127.0.0.1:{httpd.server_address[1]}', timeout=2), FakeRobot())
        assert down.get_wam_status()['code'] == 'wam_unavailable'

        # the in-process wrapper gives the same answers without HTTP
        local = KairosAgentTools(LocalWam(policy, ckpt, 'cfg.py'), FakeRobot())
        o = local.observe_robot()
        g = local.propose_wam_actions(o['observation_id'], 'pick up the cube')
        assert local.execute_chunk(o['observation_id'], g['goal_id'], H)['confirmed_rows'] == H

    json.dumps(TOOL_SCHEMAS)
    assert [t['function']['name'] for t in openai_tools()] == [t['name'] for t in TOOL_SCHEMAS]
    print('agent interface: HTTP round trip, observe/propose/execute loop and error paths OK')


if __name__ == '__main__':
    main()
