# SPDX-License-Identifier: Apache-2.0
"""Agent-facing tools around a Kairos model: observe, propose, execute.

An agent (an LLM with function calling, or a scripted planner) drives the robot through four tools:

    get_wam_status()                                   is the model ready, and for which embodiment
    observe_robot(include_images=False)               -> observation_id, state (and images)
    propose_wam_actions(observation_id, instruction)  -> goal_id: a candidate action chunk, nothing moves
    execute_chunk(observation_id, goal_id, steps)     -> runs the first `steps` rows, new observation_id

The instruction can be of any granularity -- a whole task, a subtask or an atomic motion -- and can change
from one call to the next: Kairos was pre-trained to follow all three. The agent decides how much of each
proposal to execute (e.g. a few steps near contact, then a fresh observation).

Safety rules enforced here: a goal is bound to the observation it was predicted from; execute_chunk only
runs a goal on the latest observation (else ``stale_observation``); an execution with an unknown outcome
stops dispatching for the episode (``execution_unknown``, then ``halted``). Tools never raise: they return
``{"success": false, "code", "message", "recovery", "action_sent"}``.

The robot side is yours: any object with

    observe() -> {"images": {camera: HxWx3 uint8 RGB}, "state": {column: vector}}
    execute(chunk) -> {"confirmed_rows": int, "episode_done": bool}
        chunk = {"actions": {column: [k, D]}, "fields": {field: [k, n]}, "action_fps": float, "steps": k}

using the camera / column names of your post-training config. ``execute`` should return only after the
rows ran (or were rejected); raise ``RobotRejected`` if nothing moved, any other exception if unsure.
"""
from __future__ import annotations

import itertools
import time
from collections import OrderedDict

import numpy as np

from kairos.agent.client import WamError
from kairos.agent.protocol import PROTOCOL, encode_image, error, to_json


class RobotRejected(RuntimeError):
    """Raised by a robot adapter when a command was refused before anything moved."""


TOOL_SCHEMAS = [
    dict(name='get_wam_status',
         description='Check that the Kairos world-action model is ready. Returns its embodiment (cameras, state '
                     'and action columns), action horizon and control rate. Moves nothing.',
         input_schema=dict(type='object', properties={}, additionalProperties=False)),
    dict(name='observe_robot',
         description='Take a snapshot of the robot: returns a new observation_id and the robot state. Every '
                     'proposal and execution refers to an observation_id. Moves nothing.',
         input_schema=dict(type='object', additionalProperties=False, properties=dict(
             include_images=dict(type='boolean', default=False,
                                 description='Also return the camera images (base64 JPEG).')))),
    dict(name='propose_wam_actions',
         description='Ask Kairos for a candidate action chunk from an observation and a language instruction. '
                     'The instruction may be a whole task ("tidy the table"), a subtask ("put the cup in the '
                     'sink") or an atomic motion ("lift the left hand"). Returns a goal_id and a preview; '
                     'moves nothing.',
         input_schema=dict(type='object', additionalProperties=False, required=['observation_id', 'instruction'],
                           properties=dict(
                               observation_id=dict(type='string', description='From the latest observe_robot.'),
                               instruction=dict(type='string', description='What the robot should do next.'),
                               seed=dict(type='integer', default=0, description='Sampling seed of the action chunk.')))),
    dict(name='execute_chunk',
         description='Execute the first `steps` actions of a proposed goal on the robot, then observe again. '
                     'Only works on the latest observation (the one the goal was proposed from). Returns how '
                     'many rows ran and the new observation_id.',
         input_schema=dict(type='object', additionalProperties=False,
                           required=['observation_id', 'goal_id', 'steps'],
                           properties=dict(
                               observation_id=dict(type='string'),
                               goal_id=dict(type='string'),
                               steps=dict(type='integer', minimum=1,
                                          description='How many action rows to run, 1..horizon.')))),
]


def openai_tools() -> list:
    """TOOL_SCHEMAS in the OpenAI function-calling layout."""
    return [dict(type='function', function=dict(name=t['name'], description=t['description'],
                                                parameters=t['input_schema'])) for t in TOOL_SCHEMAS]


class KairosAgentTools:
    def __init__(self, wam, robot, preview_rows: int = 1, keep: int = 32):
        """wam: KairosClient or LocalWam; robot: your adapter (see the module docstring)."""
        self.wam, self.robot, self.preview_rows, self.keep = wam, robot, int(preview_rows), int(keep)
        self.observations, self.goals = OrderedDict(), OrderedDict()
        self.latest, self.halted, self.done = None, False, False
        self._ids = {k: itertools.count(1) for k in ('obs', 'goal', 'act')}
        self._health = None

    # ------------------------------------------------------------------ helpers
    def _id(self, kind):
        return f'{kind}-{next(self._ids[kind]):04d}'

    def _remember(self, store, key, value):
        store[key] = value
        while len(store) > self.keep:
            store.popitem(last=False)

    def _new_observation(self, include_images=False) -> dict:
        obs = self.robot.observe()
        oid = self._id('obs')
        self._remember(self.observations, oid, dict(images=obs['images'], state=obs['state'], time=time.time()))
        self.latest = oid
        out = dict(observation_id=oid, state=to_json({k: np.asarray(v) for k, v in obs['state'].items()}),
                   cameras=sorted(obs['images']))
        if include_images:
            out['images'] = {k: encode_image(v, 'JPEG') for k, v in obs['images'].items()}
        return out

    # ------------------------------------------------------------------ tools
    def get_wam_status(self) -> dict:
        try:
            self._health = h = self.wam.health()
        except WamError as e:
            return error(e.code, str(e))
        return dict(success=True, ready=bool(h.get('ready')), protocol=h.get('protocol'),
                    model=h.get('model'), embodiments=h.get('embodiments'), horizon=h.get('horizon'),
                    action_fps=h.get('action_fps'), halted=self.halted, action_sent=False)

    def observe_robot(self, include_images: bool = False) -> dict:
        try:
            return dict(success=True, action_sent=False, **self._new_observation(bool(include_images)))
        except Exception as e:  # noqa: BLE001
            return error('robot_error', f'observe failed: {type(e).__name__}: {e}')

    def propose_wam_actions(self, observation_id: str, instruction: str, seed: int = 0) -> dict:
        obs = self.observations.get(observation_id)
        if obs is None:
            return error('invalid_argument', f'unknown observation_id {observation_id!r}')
        if not isinstance(instruction, str) or not instruction.strip():
            return error('invalid_argument', 'instruction must be a non-empty string')
        t0 = time.time()
        try:
            out = self.wam.predict(images=obs['images'], state=obs['state'], instruction=instruction, seed=int(seed))
        except WamError as e:
            return error(e.code, str(e))
        gid = self._id('goal')
        self._remember(self.goals, gid, dict(observation_id=observation_id, instruction=instruction,
                                             actions=out['actions'], fields=out['fields'],
                                             horizon=int(out['horizon']), action_fps=out['action_fps']))
        k = self.preview_rows
        return dict(success=True, goal_id=gid, observation_id=observation_id, instruction=instruction,
                    horizon=int(out['horizon']), action_fps=out['action_fps'],
                    shape={c: list(a.shape) for c, a in out['actions'].items()},
                    preview={c: to_json(a[:k]) for c, a in out['actions'].items()},
                    checkpoint=out.get('checkpoint'), elapsed_s=round(time.time() - t0, 3), action_sent=False)

    def execute_chunk(self, observation_id: str, goal_id: str, steps: int) -> dict:
        if self.halted:
            return error('halted', 'an earlier execution ended with an unknown outcome', action_sent=False)
        if self.done:
            return error('episode_done', 'the robot reported the end of the episode')
        goal = self.goals.get(goal_id)
        if goal is None:
            return error('unknown_goal', f'unknown goal_id {goal_id!r}')
        if observation_id != self.latest or goal['observation_id'] != observation_id:
            return error('stale_observation', f'goal {goal_id} was proposed from {goal["observation_id"]}, '
                                              f'the latest observation is {self.latest}')
        try:
            steps = int(steps)
        except (TypeError, ValueError):
            return error('invalid_argument', 'steps must be an integer')
        if not 1 <= steps <= goal['horizon']:
            return error('invalid_argument', f'steps must be in 1..{goal["horizon"]}')
        chunk = dict(actions={c: a[:steps] for c, a in goal['actions'].items()},
                     fields={f: a[:steps] for f, a in goal['fields'].items()},
                     action_fps=goal['action_fps'], steps=steps)
        aid = self._id('act')
        try:
            res = self.robot.execute(chunk) or {}
        except RobotRejected as e:
            return error('robot_error', f'{aid}: {e}', action_sent=False)
        except Exception as e:  # noqa: BLE001 - the outcome is unknown: stop dispatching
            self.halted = True
            out = error('execution_unknown', f'{aid}: {type(e).__name__}: {e}', action_sent=None)
            out.update(action_id=aid, confirmed_rows=None)
            return out
        confirmed = int(res.get('confirmed_rows', steps))
        self.done = bool(res.get('episode_done', False))
        out = dict(success=True, action_id=aid, action_sent=confirmed > 0, goal_id=goal_id,
                   requested_rows=steps, confirmed_rows=confirmed, episode_done=self.done)
        try:
            new = self._new_observation()
        except Exception as e:  # noqa: BLE001 - the rows ran; only the follow-up snapshot failed
            out.update(observation_id=None, observe_error=f'{type(e).__name__}: {e}')
            return out
        out.update(observation_id=new['observation_id'], state=new['state'])
        return out

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, arguments: dict | None = None) -> dict:
        """Run a tool by name with a JSON argument object (what an LLM tool call carries)."""
        fn = {t['name']: getattr(self, t['name']) for t in TOOL_SCHEMAS}.get(name)
        if fn is None:
            return error('invalid_argument', f'unknown tool {name!r}')
        try:
            return fn(**(arguments or {}))
        except TypeError as e:
            return error('invalid_argument', str(e))

    @staticmethod
    def schemas() -> list:
        return TOOL_SCHEMAS


__all__ = ['KairosAgentTools', 'RobotRejected', 'TOOL_SCHEMAS', 'openai_tools', 'PROTOCOL']
