"""Single-GPU HTTP service. Inputs are physical UAS state and composed RGB.

Simulation clients own camera composition, native state encoding, and control
conversion. This service owns checkpoint, benchmark masks and normalization.
"""
import os
import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import numpy as np
from PIL import Image
from evaluation.load_model import load_model
from evaluation.normalization import TrainingNormalizer, normalization_identity
from evaluation.slots import CONTRACTS as ALL_CONTRACTS
CONTRACTS = ALL_CONTRACTS
from evaluation.conditioning import TrainingConditioning
from evaluation.semantics import run_semantics, semantic_identity
from evaluation.g32_model import inference_kwargs
from evaluation.semantics import HEAD_ROUTES

EVALUATION_PROTOCOL = 'uas-g32-v4-short-d5'
PROMPT_CONTRACT = 'uas_embodiment_prompt_cmd_g32_v2'
LIBERO_CONTRACT = dict(action='libero_wholebody_chunk_anchor_v2_osc_scaled',
                       gripper='openness_0_closed_1_open', rot6d='column_major')


class Policy:
    def __init__(self, args):
        self.semantic_contract = run_semantics(args.checkpoint)
        self.semantic_contract_sha256 = semantic_identity(args.checkpoint)
        self.normalization_identity = normalization_identity(args.checkpoint)
        self.model = load_model(args.training_root, args.checkpoint, args.scratch)
        self.numerical_execution = None
        kernel_profile = os.environ.get("KAIROS_EVAL_KERNEL_PROFILE")
        if kernel_profile:
            from evaluation.numerics import install_profile
            self.numerical_execution = install_profile(kernel_profile)
        self.conditioning = TrainingConditioning(self.model.evaluation_training_config, args.checkpoint)
        self.normalizers = {name: TrainingNormalizer(args.training_root, name, args.checkpoint) for name in CONTRACTS}
        self.checkpoint = args.checkpoint
        self.model_contract = self.model.evaluation_model_contract
        self._head_lock = threading.RLock()

    def predict(self, request):
        benchmark = request['benchmark']
        if benchmark not in HEAD_ROUTES:
            raise ValueError('Unknown benchmark head')
        with self._head_lock:
            head = self.model.pipe.dit.action_dit.head_real
            head.select(HEAD_ROUTES[benchmark])
            for field in ('action_encoder_real', 'proprio_encoder'):
                if getattr(self.model.pipe.dit.action_dit, field).active != HEAD_ROUTES[benchmark]:
                    raise RuntimeError('Input/output encoder route mismatch')
            result = self._predict(request)
            if head.active != HEAD_ROUTES[benchmark]:
                raise RuntimeError('Benchmark head changed during prediction')
            result['action_output_head'] = head.active
            result['action_head_contract'] = 'benchmark_head_real_v1'
            return result

    def _predict(self, request):
        import torch
        benchmark = request['benchmark']
        if benchmark not in CONTRACTS:
            raise ValueError('Unknown benchmark')
        normalizer = self.normalizers[benchmark]
        state = np.asarray(request['state_uas'], dtype=np.float32)
        if state.shape != (256,) or not np.isfinite(state).all():
            raise ValueError('state_uas must be a finite physical 256-vector')
        horizon = int(request.get('horizon', 64 if benchmark == 'robotwin' else 36))
        if horizon != (64 if benchmark == 'robotwin' else 36):
            raise ValueError('G32 evaluation horizon differs from its training branch')
        steps = int(request.get('denoising_steps', 5))
        if steps != 5:
            raise ValueError('This evaluation protocol requires five denoising steps')
        image = Image.open(io.BytesIO(base64.b64decode(request['image_png'], validate=True))).convert('RGB')
        if image.width * image.height > 4194304:
            raise ValueError('Composed image must be at most 4M pixels')
        image = self.conditioning.image(benchmark,image)
        state, state_mask = normalizer.state(state[None])
        action_mask = np.broadcast_to(CONTRACTS[benchmark].mask('action'), (1, horizon, 256)).copy()
        # Match the short temporal bucket used by the training sources. Omitting
        # these rates silently selects legacy integer-position RoPE at inference.
        temporal = inference_kwargs(self.model.evaluation_training_config, benchmark, horizon)
        # The training snapshot applies the UAS input mask at every solver step.
        if os.environ.get('KAIROS_INACTIVE_SLOT_MODE') != 'uas_input_mask_v1':
            raise ValueError('Benchmark heads require trained input-mask inference')
        from kairos.inference.policy import predict_action_chunk
        result = predict_action_chunk(self.model,
            prompt=self.conditioning.prompt(benchmark,request['prompt']), input_image=image,
            height=image.height, width=image.width,
            robot_state=torch.as_tensor(state, device='cuda', dtype=torch.bfloat16),
            robot_state_mask=torch.as_tensor(state_mask, device='cuda'),
            robot_action_mask=torch.as_tensor(action_mask, device='cuda'),
            **temporal,
            num_inference_steps=steps, cfg_scale=1.0,
            seed=int(request.get('seed', 0)), progress_bar_cmd=lambda x: x,
        )
        if not isinstance(result, dict) or result.get('action') is None:
            raise RuntimeError('Model did not return actions')
        values = result['action'].detach().float().cpu().numpy()
        if values.shape != (1, horizon, 256) or not np.isfinite(values).all():
            raise RuntimeError(f'Invalid model action output {values.shape}')
        if np.any(values[~action_mask] != 0):
            raise RuntimeError('Model did not keep inactive UAS slots zero')
        physical, mask = normalizer.action(values[0])
        return dict(benchmark=benchmark, checkpoint=self.checkpoint,
                    denoising_steps=steps, evaluation_protocol=EVALUATION_PROTOCOL,
                    inactive_slot_mode=os.environ.get('KAIROS_INACTIVE_SLOT_MODE', 'legacy'),
                    action_fps=temporal['action_fps'], video_fps=temporal['fps'],
                    vae_frames=temporal['num_frames'], co_latent_horizon=temporal['co_latent_horizon'],
                    co_latent_fps=temporal['co_latent_fps'],
                    latent_action_codenoise=bool(temporal['co_latent_horizon'] > 0),
                    prompt_contract=PROMPT_CONTRACT,
                    image_size=[image.width,image.height],
                    action_uas=physical.tolist(), action_slots=list(CONTRACTS[benchmark].action))


def main():
    parser = argparse.ArgumentParser()
    for key in ('training-root', 'checkpoint', 'scratch'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8008)
    args = parser.parse_args()
    policy = Policy(args)

    server = make_server(policy, args.host, args.port)
    print(f'SERVING {args.host}:{args.port}', flush=True)
    server.serve_forever()


def make_server(policy, host, port):
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != '/health':
                return self.reply(404, {'error': 'Unknown endpoint'})
            self.reply(200, dict(checkpoint=policy.checkpoint, benchmarks=list(CONTRACTS),
                                semantic_contract=getattr(policy, 'semantic_contract', None),
                                semantic_contract_sha256=getattr(policy, 'semantic_contract_sha256', 'legacy'),
                                 normalization_identity=getattr(policy, "normalization_identity", "legacy"),
                                active_normalization_sha256={k:v.sha256 for k,v in getattr(policy,"normalizers",{}).items()},
                                evaluation_protocol=EVALUATION_PROTOCOL,
                                numerical_execution=getattr(policy, 'numerical_execution', None),
                                denoising_steps=5, model_contract=policy.model_contract,
                                inactive_slot_mode=os.environ.get('KAIROS_INACTIVE_SLOT_MODE', 'legacy'),
                                latent_action_codenoise=os.environ.get('KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE', '0') != '1',
                                libero_contract=LIBERO_CONTRACT, conditioning='uas_g32_run_snapshot_v1',
                                prompt_contract=PROMPT_CONTRACT))

        def do_POST(self):
            if self.path != '/predict':
                return self.reply(404, {'error': 'Unknown endpoint'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 16 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                request = json.loads(self.rfile.read(length))
                with inference_lock:
                    result = policy.predict(request)
            except (ValueError, KeyError, TypeError) as exc:
                return self.reply(400, {'error': str(exc)})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                return self.reply(500, {'error': str(exc)})
            self.reply(200, result)

    class QueuedHTTPServer(ThreadingHTTPServer):
        # Health remains responsive while model calls are serialized by the lock.
        request_queue_size = 128

    return QueuedHTTPServer((host, port), Handler)


if __name__ == '__main__':
    main()
