# SPDX-License-Identifier: Apache-2.0
"""Kairos action policy: camera images + robot state + instruction -> an action chunk.

    from kairos.inference.policy import KairosPolicy
    policy = KairosPolicy('configs/posttrain/example_lerobot.py', 'work/step-15000-ema.safetensors')
    out = policy.predict(images={'observation.images.top': rgb_uint8_hxwx3},
                         state={'observation.state': state_vector},
                         prompt='pick up the cube')
    out['fields']['arm_joint.left']   # [horizon, 7] absolute joint targets
    out['columns']['action']          # [horizon, D] in your dataset's action layout (NaN where unmapped)

The embodiment mapping, image size, horizon and normalization stats are read from the same
post-training config that trained the checkpoint, so training and inference cannot drift apart.
Model switches (one-step video, co-denoising, UAS input mask) are read from the checkpoint's own
metadata (``kairos_wam_switches``), exactly as the model was trained.
"""
from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from kairos.datasets.lerobot_posttrain_dataset import (
    PROMPT_TEMPLATE, _SIDE_FIELDS, canonical_frame, check_embodiments, select_embodiment)
from kairos.datasets.uas_wholebody.schema import (
    _pack_absolute, encode_sequence, quat_to_rotmat, rot6d_to_rotmat, rotmat_to_quat)
from kairos.datasets.uas_wholebody.stats import denormalize_q1_q99, normalize_q1_q99

SWITCH_KEYS = ('simple_wam_cfg', 'co_denoise_cfg', 'uas_input_mask_cfg', 'benchmark_input_encoders')


def apply_checkpoint_switches(model, checkpoint: str, *, switches=None) -> dict:
    """Configure the pipeline with the switches recorded in the checkpoint (absent == off)."""
    from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import read_checkpoint_switches
    from kairos.pipelines.diffsynth._impl.pipelines.aceworld_video_3_1_pre_wam import (
        normalize_co_denoise_cfg, normalize_simple_wam_cfg, normalize_uas_input_mask_cfg)
    rec = switches if switches is not None else read_checkpoint_switches(checkpoint, handled_keys=SWITCH_KEYS) or {}
    pipe = model.pipe
    if (rec.get('benchmark_input_encoders') or {}).get('enabled'):
        from kairos.inference.benchmark_heads import BenchmarkHead, BenchmarkEncoder
        action = pipe.dit.action_dit
        if not isinstance(action.head_real, BenchmarkHead) or any(
                not isinstance(getattr(action, field), BenchmarkEncoder)
                for field in ('action_encoder_real', 'proprio_encoder')):
            raise ValueError('Checkpoint requires native benchmark input/output banks')
    pipe.simple_wam_cfg = normalize_simple_wam_cfg(rec.get('simple_wam_cfg'))
    pipe.co_denoise_cfg = normalize_co_denoise_cfg(rec.get('co_denoise_cfg'))
    pipe.uas_input_mask_cfg = normalize_uas_input_mask_cfg(rec.get('uas_input_mask_cfg'))
    pipe._validate_simple_wam_co_denoise()
    return dict(simple_wam=pipe.simple_wam_cfg, co_denoise=pipe.co_denoise_cfg,
                uas_input_mask=pipe.uas_input_mask_cfg)


def _ensure_single_process_group():
    """The model code queries torch.distributed; give a stand-alone process a 1-rank group."""
    import tempfile
    import torch.distributed as dist
    if not dist.is_initialized():
        dist.init_process_group('gloo', init_method='file://' + tempfile.mktemp(prefix='kairos_pg_'), rank=0, world_size=1)


def build_model(config: dict, checkpoint: str, device: str = 'cuda', *, switches=None):
    from mmengine.config import Config
    from kairos.pipelines import build_model_pipeline
    _ensure_single_process_group()
    import copy
    from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import read_checkpoint_switches
    if switches is None:
        switches = read_checkpoint_switches(checkpoint, handled_keys=SWITCH_KEYS) or {}
    else:
        from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import validate_switch_record
        validate_switch_record(switches, handled_keys=SWITCH_KEYS, source=str(checkpoint))
    pipeline = copy.deepcopy(config['pipeline'])
    import os
    if os.environ.get('KAIROS_VAE'):
        pipeline['model_paths'] = json.dumps([os.environ['KAIROS_VAE']])
    if os.environ.get('KAIROS_TEXT_ENCODER'):
        pipeline['pipeline_args']['text_encoder_config']['model_path'] = os.environ['KAIROS_TEXT_ENCODER']
    banks = switches.get('benchmark_input_encoders', {})
    if banks.get('enabled'):
        from kairos.inference.benchmark_heads import HEADS
        if (banks.get('version') != 'benchmark_inputs_v1' or banks.get('heads') != list(HEADS)
                or banks.get('fields') != ['action_encoder_real', 'proprio_encoder']):
            raise ValueError('Unsupported benchmark input encoder architecture')
        pipeline['pipeline_args']['dit_config']['action_dit']['benchmark_banks'] = True
    model_cfg = Config(pipeline)
    model_cfg.exec_mode = 'infer'
    model_cfg.pretrained_dit = checkpoint
    if banks.get('enabled'):
        model_cfg.pipeline_args['load_dit_fn'] = 'strict_load'
    for name in ('video_dit', 'action_dit'):
        model_cfg.pipeline_args.dit_config[name]['pretrained_path'] = ''
    if banks.get('enabled'):
        from megatron.core import parallel_state
        if not parallel_state.is_initialized():
            parallel_state.initialize_model_parallel(context_parallel_size=1)
    model = build_model_pipeline(model_cfg)
    model.checkpoint_switches = apply_checkpoint_switches(model, checkpoint, switches=switches)
    model.to(device=device)
    model.eval()
    return model


@torch.inference_mode()
def predict_action_chunk(model, **inputs):
    """Run the native action pipeline with the caller's observation contract."""
    return model.pipe(**inputs)


class KairosPolicy:
    def __init__(self, config_path: str, checkpoint: str, device: str = 'cuda',
                 num_inference_steps: int = 5, sigma_shift: float = 5.0, benchmark: str | None = None):
        self.config = runpy.run_path(str(config_path))
        train = dict(self.config['data']['train'])
        self.embs = check_embodiments(train['embodiment'])
        self.emb = next(iter(self.embs.values()))   # replaced per call when the config has variants
        self.width, self.height = int(train.get('width', 448)), int(train.get('height', 256))
        self.horizon = int(train.get('action_horizon', 32))
        self.ratio = int(train.get('video_action_ratio', 4))
        self.stats = json.loads(Path(train['stats_path']).read_text())
        self.prompt_template = train.get('prompt_template', PROMPT_TEMPLATE)
        infer = dict(self.config.get('infer_cfg', {}))
        self.native_fps = float(infer['action_fps'])
        self.video_fps = self.native_fps / self.ratio
        self.rope_base_fps = float(infer.get('fps_rope_base_fps', 16.0))
        self.action_rope_mode = infer.get('action_rope_mode', 'physical')
        self.action_start_frame_offset = float(infer.get('action_start_frame_offset', 1.0))
        self.steps, self.sigma_shift, self.device = int(num_inference_steps), float(sigma_shift), device
        self.model = build_model(self.config, checkpoint, device)
        self.switches = self.model.checkpoint_switches
        from kairos.inference.benchmark_heads import BenchmarkHead
        head = getattr(self.model.pipe.dit.action_dit, 'head_real', None)
        if isinstance(head, BenchmarkHead):
            if benchmark is None:
                raise ValueError('This checkpoint requires an explicit benchmark bank name')
            head.select(benchmark)
        elif benchmark is not None:
            raise ValueError('A benchmark bank was requested for a checkpoint without banks')
        # Which UAS dimensions this embodiment supervises: encode one dummy window.
        self._action_mask = None

    # ---------------------------------------------------------------- encoding
    def _canvas(self, images: dict) -> Image.Image:
        arrays = []
        for key in self.emb['cameras']:
            if key not in images:
                raise KeyError(f'missing camera {key!r}; expected {self.emb["cameras"]}')
            a = np.asarray(images[key])
            if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
                raise ValueError(f'{key}: expected HxWx3 uint8 RGB, got {a.shape} {a.dtype}')
            arrays.append(a)
        h = min(a.shape[0] for a in arrays)
        arrays = [a if a.shape[0] == h else np.asarray(Image.fromarray(a).resize(
            (round(a.shape[1] * h / a.shape[0]), h), Image.Resampling.BILINEAR)) for a in arrays]
        return Image.fromarray(np.concatenate(arrays, axis=1)).resize(
            (self.width, self.height), Image.Resampling.BILINEAR)

    def _encode_state(self, state: dict):
        """Normalized UAS state at t0, its mask, the action mask and the raw anchor (for decoding)."""
        row = {c: np.asarray(v, np.float32) for c, v in state.items()}
        self.emb = select_embodiment(self.embs, row)
        # The action mask only depends on which fields the embodiment declares, so a dummy
        # target row (zeros, identity rotations) gives it without knowing any future value.
        batch = encode_sequence([canonical_frame(row, self.emb['state'], self.emb)],
                                [canonical_frame(self._dummy_action_row(), self.emb['action'], self.emb)],
                                self.emb['arm_control_mode'])
        sv = normalize_q1_q99(batch.states, self.stats['state'], batch.states_mask)
        anchor = canonical_frame(row, self.emb['state'], self.emb).select_arm_control(self.emb['arm_control_mode'])
        anchor_raw, _ = _pack_absolute(anchor)
        return sv[0], batch.states_mask[0], batch.actions_mask[0], anchor_raw

    def _dummy_action_row(self) -> dict:
        width = {}
        for column, idx in self.emb['action'].values():
            width[column] = max(width.get(column, 0), max(idx) + 1)
        row = {c: np.zeros(w, np.float32) for c, w in width.items()}
        w_pos = 6 if self.emb['quaternion_order'] == 'xyzw' else 3
        for name, (column, idx) in self.emb['action'].items():
            if name.startswith('eef_pose'):
                row[column][list(idx)[w_pos]] = 1.0
        return row

    # ---------------------------------------------------------------- decoding
    def decode(self, uas_norm: np.ndarray, action_mask: np.ndarray, anchor_raw: np.ndarray) -> dict:
        """Normalized UAS-256 actions [H, 256] -> {field name: [H, n]} in the native units."""
        mask = np.broadcast_to(action_mask, uas_norm.shape)
        raw = denormalize_q1_q99(np.where(mask, uas_norm, 0).astype(np.float32), self.stats['action'], mask)
        fields = {}
        grip = self.emb['gripper']
        for name, (column, idx) in self.emb['action'].items():
            slot, off, _ = _SIDE_FIELDS[name]
            n = len(list(idx))
            if slot == 'arm_joint':
                fields[name] = raw[:, off: off + n]
            elif slot == 'leg_joint':
                fields[name] = raw[:, 150 + off: 150 + off + n]
            elif slot == 'dex_hand_joint':
                fields[name] = raw[:, 34 + off: 34 + off + n]
            elif slot == 'gripper':
                o = np.clip(raw[:, 32 + off], 0.0, 1.0)
                fields[name] = (float(grip['closed']) + o * (float(grip['open']) - float(grip['closed'])))[:, None]
            elif slot == 'torso':              # dataset-defined channels, stored as given
                fields[name] = raw[:, 144 + off: 144 + off + n]
            elif slot in ('waist', 'head'):   # delta slots: relative to the state at t0
                start = 130 if slot == 'waist' else 135
                fields[name] = raw[:, start: start + n] + anchor_raw[start: start + n]
            elif slot == 'eef_pose':           # position delta + rotation R_t = R_delta @ R_anchor
                base = 14 + off * 9
                pos = raw[:, base: base + 3] + anchor_raw[base: base + 3]
                Ra = rot6d_to_rotmat(anchor_raw[base + 3: base + 9].copy())
                quats = np.stack([rotmat_to_quat(rot6d_to_rotmat(r.copy()) @ Ra) for r in raw[:, base + 3: base + 9]])
                if self.emb['quaternion_order'] == 'wxyz':
                    quats = quats[:, [3, 0, 1, 2]]
                fields[name] = np.concatenate([pos, quats], axis=1)
        return fields

    def to_columns(self, fields: dict) -> dict:
        """{column: [H, D]} in the dataset's own layout; indices not mapped by the embodiment are NaN."""
        cols = {}
        for name, (column, idx) in self.emb['action'].items():
            idx = list(idx)
            width = max(idx) + 1
            cur = cols.get(column)
            if cur is None or cur.shape[1] < width:
                new = np.full((self.horizon, width), np.nan, np.float32)
                if cur is not None:
                    new[:, :cur.shape[1]] = cur
                cols[column] = cur = new
            cur[:, idx] = fields[name]
        return cols

    # ---------------------------------------------------------------- predict
    def _num_frames(self):
        if (getattr(self.model.pipe, 'simple_wam_cfg', None) or {}).get('enabled'):
            return 1 + self.horizon // self.ratio
        return 1

    @torch.inference_mode()
    def predict(self, images: dict, state: dict, prompt: str, seed: int = 0) -> dict:
        canvas = self._canvas(images)
        sv, sm, am, anchor_raw = self._encode_state(state)
        n = self._num_frames()
        kwargs = {}
        if (getattr(self.model.pipe, 'co_denoise_cfg', None) or {}).get('enabled'):
            kwargs = dict(co_latent_horizon=self.horizon, co_latent_fps=self.native_fps)
        t = lambda x: torch.from_numpy(np.asarray(x)[None]).to(self.device)
        out = predict_action_chunk(self.model,
            prompt=[self.prompt_template.format(task=prompt.strip())],
            input_video=[[canvas] * n], input_image=[canvas], negative_prompt='',
            height=self.height, width=self.width, num_frames=n, num_inference_steps=self.steps,
            seed=int(seed), cfg_scale=1.0, sigma_shift=self.sigma_shift, tiled=True, progress_bar_cmd=lambda x: x,
            robot_state=t(sv).unsqueeze(1), robot_state_mask=t(sm).unsqueeze(1),
            robot_action_mask=t(np.broadcast_to(am, (self.horizon, am.shape[-1])).copy()),
            robot_action_horizon=self.horizon, wam_infer_mode='action', action_domain='real',
            fps=self.video_fps, action_fps=self.native_fps, fps_rope_base_fps=self.rope_base_fps,
            action_rope_mode=self.action_rope_mode, action_start_frame_offset=self.action_start_frame_offset,
            **kwargs)
        pred = out['action']
        pred = pred.detach().float().cpu().numpy() if isinstance(pred, torch.Tensor) else np.asarray(pred)
        pred = pred.reshape(self.horizon, 256)
        if not np.isfinite(pred).all():
            raise FloatingPointError('non-finite model action')
        fields = self.decode(pred, am, anchor_raw)
        return dict(uas=pred, fields=fields, columns=self.to_columns(fields))
