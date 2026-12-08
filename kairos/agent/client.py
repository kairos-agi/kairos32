# SPDX-License-Identifier: Apache-2.0
"""Clients of the Kairos model service. Both expose ``health()`` and ``predict(...)`` with the same output.

    wam = KairosClient('http://gpu-host:8000')        # a running kairos.agent.server
    wam = LocalWam(policy, checkpoint, config)          # or an in-process KairosPolicy
    out = wam.predict(images={'observation.images.top': rgb}, state={'observation.state': q},
                      instruction='put the cup on the plate')
    out['actions']['action']                            # numpy [horizon, D], NaN where unmapped
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import numpy as np

from kairos.agent.protocol import PROTOCOL, encode_image, from_json_array


class WamError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _arrays(out: dict) -> dict:
    out = dict(out)
    out['actions'] = {k: from_json_array(v) for k, v in out['actions'].items()}
    out['fields'] = {k: from_json_array(v) for k, v in out['fields'].items()}
    return out


class KairosClient:
    def __init__(self, url: str, timeout: float = 60.0, image_format: str = 'PNG'):
        self.url, self.timeout, self.image_format = url.rstrip('/'), timeout, image_format

    def _call(self, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(self.url + path, method='POST' if body is not None else 'GET',
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                info = json.loads(e.read())
            except Exception:  # noqa: BLE001
                info = {}
            raise WamError(info.get('code', 'prediction_failed' if e.code >= 500 else 'invalid_argument'),
                           info.get('error', str(e))) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise WamError('wam_unavailable', str(e)) from None

    def health(self) -> dict:
        h = self._call('/health')
        if h.get('protocol') != PROTOCOL:
            raise WamError('protocol_mismatch', f'service protocol {h.get("protocol")!r}, expected {PROTOCOL!r}')
        return h

    def predict(self, images: dict, state: dict, instruction: str, seed: int = 0) -> dict:
        body = dict(instruction=instruction, seed=int(seed),
                    images={k: encode_image(v, self.image_format) for k, v in images.items()},
                    state={k: np.asarray(v, np.float32).tolist() for k, v in state.items()})
        return _arrays(self._call('/predict', body))


class LocalWam:
    """The same interface over an in-process KairosPolicy (no HTTP)."""

    def __init__(self, policy, checkpoint: str, config: str):
        from kairos.agent.server import WamService, describe
        self.service = WamService(policy, describe(policy, checkpoint, config))

    def health(self) -> dict:
        return self.service.health

    def predict(self, images: dict, state: dict, instruction: str, seed: int = 0) -> dict:
        return _arrays(self.service.predict(images, state, instruction, seed))
