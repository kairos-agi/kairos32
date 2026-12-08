# SPDX-License-Identifier: Apache-2.0
"""Wire format of the Kairos agent interface (docs/AGENT_API.md).

Shared by the model service (``kairos.agent.server``), its client (``kairos.agent.client``) and the agent
tools (``kairos.agent.tools``). Everything that crosses a process boundary is plain JSON: images are
base64-encoded PNG/JPEG, arrays are nested lists, and values a robot does not have (NaN) are ``null``.
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

PROTOCOL = 'kairos-wam-agent-v1'

# Error codes returned by the agent tools as {"success": false, "code": ..., "recovery": ...}.
RECOVERY = {
    'wam_unavailable': 'The model service is not reachable or not ready. Call get_wam_status, then retry.',
    'protocol_mismatch': 'The model service speaks another protocol or embodiment. Check the service configuration.',
    'invalid_argument': 'Fix the arguments as described in the message and call the tool again.',
    'stale_observation': 'The robot has moved since this observation. Call observe_robot and use the new observation_id.',
    'unknown_goal': 'Call propose_wam_actions on the latest observation to get a new goal_id.',
    'prediction_failed': 'The model could not predict actions. Retry, possibly with another seed or instruction.',
    'robot_error': 'The robot rejected the command before moving. Inspect the robot, then observe_robot again.',
    'execution_unknown': 'Execution was interrupted and the robot state is unknown. Dispatching is stopped for this episode.',
    'halted': 'Dispatching is stopped for this episode after an execution of unknown outcome.',
    'episode_done': 'The episode has ended. Start a new episode on the robot side.',
}


def error(code: str, message: str, action_sent=False) -> dict:
    return dict(success=False, code=code, message=message, recovery=RECOVERY[code], action_sent=action_sent)


def encode_image(rgb: np.ndarray, fmt: str = 'PNG', quality: int = 90) -> str:
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError(f'expected an HxWx3 uint8 RGB image, got {a.shape} {a.dtype}')
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format=fmt, **({'quality': quality} if fmt.upper() == 'JPEG' else {}))
    return base64.b64encode(buf.getvalue()).decode('ascii')


def decode_image(b64: str) -> np.ndarray:
    if not isinstance(b64, str):
        raise ValueError('images must be base64-encoded PNG or JPEG strings')
    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        return np.asarray(im.convert('RGB'))


def to_json(x):
    """numpy arrays / scalars -> JSON-safe Python values (NaN and inf -> null)."""
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_json(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def from_json_array(x) -> np.ndarray:
    """Nested lists with null -> float32 array with NaN."""
    return np.asarray([[np.nan if v is None else v for v in row] for row in x], np.float32)
