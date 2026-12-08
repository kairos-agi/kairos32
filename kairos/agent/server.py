# SPDX-License-Identifier: Apache-2.0
"""HTTP model service for one post-trained Kairos checkpoint.

    python -m kairos.agent.server --config configs/posttrain/my_robot.py \\
        --checkpoint work/my_robot/step-15000-ema.safetensors --port 8000

GET  /health   model identity, embodiment contract (cameras, state / action columns), horizon, clocks
POST /predict  {"instruction", "images": {camera: base64}, "state": {column: [...]}, "seed"}
               -> {"actions": {column: [[...]] x horizon}, "fields": {...}, ...}

One model per process; requests are served one at a time on the GPU. Errors: HTTP 400 for a bad request,
500 for a failed prediction, body {"error": message, "code": ...}. See docs/AGENT_API.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from kairos.agent.protocol import PROTOCOL, decode_image, to_json


def _columns(spec: dict) -> dict:
    """{field: (column, indices)} -> {column: width}."""
    width = {}
    for column, idx in spec.values():
        width[column] = max(width.get(column, 0), max(list(idx)) + 1)
    return width


def describe(policy, checkpoint: str, config: str) -> dict:
    """The contract a client needs: what to send, what comes back, and which model answers."""
    st = Path(checkpoint).stat()
    with open(checkpoint, 'rb') as fh:                   # safetensors header: cheap, stable model identity
        header = fh.read(8 + int.from_bytes(fh.read(8), 'little'))
    embodiments = []
    for name, emb in policy.embs.items():
        embodiments.append(dict(
            name=emb.get('name', name), cameras=list(emb['cameras']), arm_control_mode=emb['arm_control_mode'],
            state=_columns(emb['state']), action=_columns(emb['action']),
            action_fields={f: len(list(idx)) for f, (_, idx) in emb['action'].items()},
            gripper=emb.get('gripper')))
    return dict(
        ready=True, protocol=PROTOCOL,
        model=dict(checkpoint=Path(checkpoint).name, checkpoint_bytes=st.st_size,
                   checkpoint_header_sha256=hashlib.sha256(header).hexdigest(),
                   config=Path(config).name, switches=to_json(policy.switches)),
        embodiments=embodiments, horizon=policy.horizon, action_fps=policy.native_fps,
        denoising_steps=policy.steps, image_size=[policy.width, policy.height])


class _Handler(BaseHTTPRequestHandler):
    service = None   # set on the class by serve()

    def _send(self, code: int, body: dict):
        data = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):   # one short line per request
        print(f'[kairos.agent.server] {self.address_string()} {fmt % args}', flush=True)

    def do_GET(self):
        if self.path.rstrip('/') != '/health':
            return self._send(404, dict(error=f'unknown path {self.path}', code='not_found'))
        self._send(200, self.service.health)

    def do_POST(self):
        if self.path.rstrip('/') != '/predict':
            return self._send(404, dict(error=f'unknown path {self.path}', code='not_found'))
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            instruction = req.get('instruction')
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError('"instruction" must be a non-empty string')
            if not isinstance(req.get('images'), dict) or not isinstance(req.get('state'), dict):
                raise ValueError('"images" and "state" must be objects keyed by camera / column name')
            images = {k: decode_image(v) for k, v in req['images'].items()}
            state = {k: np.asarray(v, np.float32) for k, v in req['state'].items()}
            seed = int(req.get('seed', 0))
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return self._send(400, dict(error=str(exc), code='invalid_argument'))
        try:
            self._send(200, self.service.predict(images, state, instruction, seed))
        except (KeyError, ValueError) as exc:      # missing camera / column, wrong shapes
            self._send(400, dict(error=str(exc), code='invalid_argument'))
        except Exception as exc:                    # noqa: BLE001 - report any model failure to the client
            self._send(500, dict(error=f'{type(exc).__name__}: {exc}', code='prediction_failed'))


class WamService:
    """A policy (anything with ``predict(images, state, prompt, seed)``) plus its health record."""

    def __init__(self, policy, health: dict):
        self.policy, self.health, self.lock = policy, health, threading.Lock()

    def predict(self, images, state, instruction, seed=0) -> dict:
        t0 = time.time()
        with self.lock:
            out = self.policy.predict(images=images, state=state, prompt=instruction, seed=seed)
        return dict(protocol=PROTOCOL, checkpoint=self.health['model']['checkpoint'],
                    instruction=instruction, seed=seed, horizon=int(self.health['horizon']),
                    action_fps=self.health['action_fps'], elapsed_s=round(time.time() - t0, 3),
                    actions=to_json(out['columns']), fields=to_json(out['fields']))


def serve(service: WamService, host: str = '0.0.0.0', port: int = 8000) -> ThreadingHTTPServer:
    handler = type('Handler', (_Handler,), {'service': service})
    return ThreadingHTTPServer((host, port), handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='the post-training config that trained the checkpoint')
    ap.add_argument('--checkpoint', required=True, help='post-trained EMA weights (*.safetensors)')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--denoising-steps', type=int, default=5)
    a = ap.parse_args()
    from kairos.inference.policy import KairosPolicy
    policy = KairosPolicy(a.config, a.checkpoint, device=a.device, num_inference_steps=a.denoising_steps)
    httpd = serve(WamService(policy, describe(policy, a.checkpoint, a.config)), a.host, a.port)
    print(f'[kairos.agent.server] ready on http://{a.host}:{httpd.server_address[1]} ({PROTOCOL})', flush=True)
    httpd.serve_forever()


if __name__ == '__main__':
    main()
