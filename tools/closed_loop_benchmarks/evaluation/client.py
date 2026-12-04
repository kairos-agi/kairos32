"""HTTP client shared by simulator adapters. Never retries an inference implicitly."""
import base64
import io
import json
import os
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import numpy as np
from PIL import Image
from evaluation.slots import CONTRACTS


class PolicyClient:
    def __init__(self, url='http://127.0.0.1:8008', timeout=300):
        self.url = url.rstrip('/')
        self.timeout = float(os.environ.get('KAIROS_POLICY_TIMEOUT', timeout))

    def health(self):
        with urlopen(self.url + '/health', timeout=10) as response:
            return json.load(response)

    def predict(self, benchmark, state_uas, image, prompt, horizon=36, seed=0, denoising_steps=5):
        if benchmark not in CONTRACTS:
            raise ValueError('Unknown benchmark')
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image, dtype=np.uint8))
        stream = io.BytesIO()
        image.convert('RGB').save(stream, format='PNG')
        data = dict(benchmark=benchmark, state_uas=np.asarray(state_uas).tolist(),
                    image_png=base64.b64encode(stream.getvalue()).decode('ascii'),
                    prompt=prompt, horizon=horizon, seed=seed, denoising_steps=denoising_steps)
        request = Request(self.url + '/predict', data=json.dumps(data, allow_nan=False).encode(),
                          headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as exc:
            detail = exc.read(65536).decode('utf-8', errors='replace')
            raise RuntimeError(f'Policy HTTP {exc.code}: {detail}') from exc
        if result.get('evaluation_protocol') != 'uas-g32-v4-short-d5' or result.get('denoising_steps') != 5:
            raise RuntimeError('Server returned a different evaluation protocol')
        expected_mode = os.environ.get('KAIROS_INACTIVE_SLOT_MODE', 'legacy')
        if result.get('inactive_slot_mode', 'legacy') != expected_mode:
            raise RuntimeError('Server inactive-slot mode differs from evaluation request')
        expected_codenoise = os.environ.get('KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE', '0') != '1'
        if result.get('latent_action_codenoise') is not expected_codenoise:
            raise RuntimeError('Server latent-action co-denoise mode differs from evaluation request')
        from evaluation.semantics import HEAD_ROUTES
        if (result.get('action_output_head') != HEAD_ROUTES[benchmark] or
                result.get('action_head_contract') != 'benchmark_head_real_v1'):
            raise RuntimeError('Server returned the wrong benchmark head')
        actions = np.asarray(result['action_uas'], dtype=np.float32)
        if result['benchmark'] != benchmark or result['action_slots'] != list(CONTRACTS[benchmark].action):
            raise RuntimeError('Server returned a mismatched embodiment')
        if actions.shape != (horizon,256) or not np.isfinite(actions).all():
            raise RuntimeError('Server returned invalid actions')
        inactive = ~np.asarray(CONTRACTS[benchmark].mask('action'))
        if np.any(actions[:,inactive] != 0):
            raise RuntimeError('Inactive action slots must be zero')
        return actions, result
