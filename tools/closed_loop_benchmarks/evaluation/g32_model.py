"""Strict native Kairos loading and its action-inference temporal contract.

The run's JSON is the frozen *data* configuration.  The caller must supply an
effective config reconstructed with the training method overlay; loading the
base JSON as an old, single-FFN model is deliberately rejected here.

Integration status: isolated implementation; CPU contract checks alone do not
establish a strict GPU load, action prediction, or closed-loop benchmark pass.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct


from evaluation.tos_run_contract import SOURCES as BENCHMARK_LEAVES
from evaluation.semantics import FINAL, HEAD_ROUTES, HEADS, generalist_config


def validate_method(config):
    """Reject the pre-overlay data JSON or incompatible model substitutions."""
    pipeline = config["pipeline"]
    if pipeline.get("type") != "DiffSynth_WanVideoPipeline" or pipeline.get("pipeline_type") != "WanVideoPipelineACE_3_1_Pre_WAM":
        raise ValueError("Expected the G32 WAM pipeline")
    args = pipeline["pipeline_args"]
    action = args["dit_config"]["action_dit"]
    required = dict(ffn_mode="dual", default_action_domain="real", in_dim=256, out_dim=256)
    if any(action.get(key) != value for key, value in required.items()):
        raise ValueError("The effective G32 dual-FFN config is required; the run data JSON alone is insufficient")
    heads = action["action_head_cfg"]
    if any(heads.get(key) != value for key, value in dict(action_state_dim=256, action_dim=256, latent_action_dim=32, real_action_dim=256).items()):
        raise ValueError("G32 action heads must be latent32 / real256 / state256")
    simple = args.get("simple_wam_cfg", {})
    if simple != dict(enabled=True, pure_noise_prob=0.5, pure_noise_video_loss_weight=1.0):
        raise ValueError("SimpleWAM settings differ from training")
    co = args.get("co_denoise_cfg", {})
    if not co.get("enabled") or co.get("visibility") != "mutual" or co.get("latent_loss_weight") != 1.0:
        raise ValueError("G32 mutual co-denoise settings differ from training")
    rope = args["fps_rope_cfg"]
    if rope.get("action_rope_mode") != "physical" or float(rope.get("temporal_compression_factor", 0)) != 4.0:
        raise ValueError("G32 requires the physical FPS RoPE with VAE compression 4")
    if args.get("uas_input_mask_cfg") != {"enabled": True}:
        raise ValueError("Training requires zero input masking")
    return pipeline


def checkpoint_schema(checkpoint):
    """Check complete safetensor layout and both branch heads without CUDA."""
    path = Path(checkpoint).resolve(strict=True)
    before = path.stat()
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated safetensor header")
        length = struct.unpack("<Q", raw)[0]
        if length > min(before.st_size - 8, 64 * 1024 * 1024):
            raise ValueError("Invalid safetensor header length")
        header = json.loads(stream.read(length))
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    dtype_bytes = dict(BOOL=1, U8=1, I8=1, I16=2, U16=2, F16=2, BF16=2,
                       I32=4, U32=4, F32=4, I64=8, U64=8, F64=8,
                       F8_E4M3=1, F8_E5M2=1)
    for key, tensor in tensors.items():
        shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
        width = dtype_bytes.get(tensor.get("dtype"))
        if (width is None or not isinstance(shape, list)
                or any(type(size) is not int or size < 0 for size in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int or offset < 0 for offset in offsets)
                or offsets[1] - offsets[0] != math.prod(shape) * width):
            raise ValueError("Invalid safetensor shape/dtype/byte span: " + key)
    spans = sorted(tuple(value["data_offsets"]) for value in tensors.values())
    cursor = 0
    for begin, end in spans:
        if begin != cursor or end < begin:
            raise ValueError("Incomplete or overlapping safetensor layout")
        cursor = end
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino) or after.st_size != 8 + length + cursor:
        raise ValueError("Checkpoint is incomplete or changed while checking")
    normalized = {}
    for key, value in tensors.items():
        if key.startswith("pipe.dit."):
            key = key[len("pipe.dit."):]
        elif key.startswith("dit."):
            key = key[len("dit."):]
        if key in normalized:
            raise ValueError("Duplicate normalized checkpoint key: " + key)
        normalized[key] = value
    required = {
        "action_dit.action_encoder_latent.weight": [1024, 32],
        "action_dit.action_encoder_real.weight": [1024, 256],
        "action_dit.head_latent.weight": [32, 1024],
        "action_dit.head_real.weight": [256, 1024],
    }
    for key, shape in required.items():
        if normalized.get(key, {}).get("shape") != shape:
            raise ValueError("Checkpoint is not the trained G32 architecture: " + key)
    for head in ('robocasa50','libero','libero_plus','robotwin','robodojo','simple'):
        for suffix, shape in (('weight',[256,1024]), ('bias',[256])):
            key = f'action_dit.head_real.benchmark_heads.{head}.{suffix}'
            if normalized.get(key, {}).get('shape') != shape:
                raise ValueError('Missing or incompatible benchmark head: '+key)
    for field in ('action_encoder_real', 'proprio_encoder'):
        anchors = {k:v for k,v in normalized.items() if k.startswith('action_dit.'+field+'.') and '.benchmark_encoders.' not in k}
        if not anchors: raise ValueError('Missing encoder anchors: '+field)
        for k,v in anchors.items():
            for head in ('robocasa50','libero','libero_plus','robotwin','robodojo','simple'):
                bk = k.replace(field+'.',field+'.benchmark_encoders.'+head+'.',1)
                if normalized.get(bk,{}).get('shape') != v['shape']: raise ValueError('Missing encoder bank '+bk)
    if FINAL:
        switches = generalist_config(path)['switches']
    else:
        switches = json.loads(header.get('__metadata__', {}).get('kairos_wam_switches', '{}'))
    if switches.get('co_denoise_cfg',{}).get('visibility') != 'mutual':
        raise ValueError('Expected mutual checkpoint metadata')
    if switches.get('uas_input_mask_cfg') != {'enabled': True}:
        raise ValueError('Checkpoint lacks trained input-mask metadata')
    for block in range(32):
        for branch in ("latent", "real"):
            key = f"action_dit.blocks.{block}.ffn_{branch}.0.weight"
            if normalized.get(key, {}).get("shape") != [4096, 1024]:
                raise ValueError("Missing G32 dual branch: " + key)
    return dict(tensors=len(tensors), bytes=after.st_size, latent_dim=32, real_dim=256,
                header_sha256=hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest())


def verify_model_snapshot(training_root=None):
    """Verify repository-native inference sources, without a training checkout."""
    root = Path(__file__).resolve().parents[3]
    manifest_path = Path(__file__).resolve().parents[1] / "checkpoints/420k/model_sources.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    for name, expected in manifest["files"].items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Native inference source changed: " + name)
    return root / "kairos", hashlib.sha256(raw).hexdigest()


def _leaf(config, benchmark):
    name = BENCHMARK_LEAVES[benchmark]
    leaves = config["dataset_lps"]["datasets"]
    matches = [leaf for leaf in leaves if leaf.get("dataset_name") == name]
    if len(matches) != 1:
        raise ValueError("Expected exactly one training leaf: " + name)
    return matches[0]


def temporal_contract(config, benchmark, horizon=None):
    """Reproduce raw action/latent clock and downsampled VAE clip length.

    LoadPairedLatentAction uses raw ``frame_ids[1:]``; video is subsequently
    downsampled before the VAE.  The two streams therefore have different frame
    counts and FPS, though their timestamps cover the same interval.
    """
    validate_method(config)
    leaf = _leaf(config, benchmark)
    buckets = []
    for name, bucket in leaf["bucket_cfg"].items():
        fields = name.split("_")
        video_fps, action_fps, raw_frames = float(fields[-3]), float(fields[-2]), int(fields[-1])
        action_frames = int(bucket.get("action_chunk", raw_frames - 1))
        if horizon is None or int(horizon) == action_frames:
            buckets.append((raw_frames, name, bucket, video_fps, action_fps, action_frames))
    if not buckets:
        raise ValueError(f"{benchmark} horizon {horizon} does not occur in its training buckets")
    raw_frames, name, bucket, video_fps, action_fps, action_frames = min(buckets)
    stride = int(bucket.get("video_downsample_ratio", leaf.get("video_downsample_ratio", 1)))
    if stride < 1 or raw_frames < 2 or any(not math.isfinite(rate) or rate <= 0 for rate in (video_fps, action_fps)):
        raise ValueError("Invalid training temporal bucket")
    num_frames = (raw_frames - 1) // stride + 1
    if num_frames <= 1 or (num_frames - 1) % 4:
        raise ValueError("SimpleWAM VAE frame count must contain a future and equal 4n+1")
    rope = config["pipeline"]["pipeline_args"]["fps_rope_cfg"]
    return dict(source=leaf["dataset_name"], bucket=name, raw_frames=raw_frames,
                video_downsample_ratio=stride, action_horizon=action_frames,
                num_frames=num_frames, co_latent_horizon=raw_frames - 1,
                co_latent_fps=video_fps, fps=video_fps / stride,
                action_fps=action_fps, fps_rope_base_fps=float(rope["base_fps"]),
                action_rope_mode=rope["action_rope_mode"],
                action_start_frame_offset=float(rope["action_start_frame_offset"]))


def inference_kwargs(config, benchmark, horizon=None):
    """Required G32 pipe kwargs; caller supplies state, image, prompt and seed."""
    contract = temporal_contract(config, benchmark, horizon)
    keys = ("num_frames", "co_latent_horizon", "co_latent_fps", "fps", "action_fps",
            "fps_rope_base_fps", "action_rope_mode", "action_start_frame_offset")
    kwargs = dict(**{key: contract[key] for key in keys},
                  robot_action_horizon=contract["action_horizon"],
                  action_domain="real", wam_infer_mode="action",
                  drop_visual_token_in_vlm_probs=False, tiled=False,
                  solver_method="euler", sigma_shift=5.0)
    # Retain the checkpoint's trained mutual architecture, but allow an inference
    # ablation that skips generation/noising of the latent-action stream. A zero
    # co-latent horizon selects the pipeline's ordinary UAS-only action path.
    disable = os.environ.get("KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE", "0")
    if disable not in ("0", "1"):
        raise ValueError("KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE must be 0 or 1")
    if disable == "1":
        kwargs["co_latent_horizon"] = 0
    return kwargs


def load_model(training_root, checkpoint, scratch, config_loader=None):
    """Build with native Kairos inference and strictly load all DiT weights."""
    if config_loader is None:
        raise ValueError("G32 evaluation requires the frozen run's effective config loader")
    root = Path(__file__).resolve().parents[3]
    checkpoint = Path(checkpoint).resolve(strict=True)
    snapshot, snapshot_sha = verify_model_snapshot()
    schema = checkpoint_schema(checkpoint)
    training_config = config_loader(root, checkpoint)
    validate_method(training_config)
    config = copy.deepcopy(training_config["pipeline"])
    config.update(exec_mode="infer", pretrained_dit=str(checkpoint))
    args = config["pipeline_args"]
    args["load_dit_fn"] = "strict_load"
    for component in ("video_dit", "action_dit"):
        args["dit_config"][component]["pretrained_path"] = ""
    if os.environ.get("KAIROS_SKIP_STRICT_LOAD", "0") != "0":
        raise ValueError("G32 evaluation forbids KAIROS_SKIP_STRICT_LOAD")
    import torch
    from kairos.inference.policy import build_model
    if not torch.cuda.is_available():
        raise RuntimeError("Benchmark serving requires a CUDA GPU")
    torch.cuda.set_device(0)
    from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import read_checkpoint_switches
    from kairos.inference.policy import SWITCH_KEYS
    switches = (generalist_config(checkpoint)['switches'] if FINAL else
                read_checkpoint_switches(str(checkpoint), handled_keys=SWITCH_KEYS))
    if switches is None or switches.get('uas_input_mask_cfg') != {'enabled': True}:
        raise ValueError('Checkpoint must record the trained input mask')
    if args.get('uas_input_mask_cfg') != switches['uas_input_mask_cfg']:
        raise ValueError('Checkpoint/input-mask configuration mismatch')
    from kairos.pipelines.diffsynth._impl.pipelines import aceworld_video_3_1_pre_wam as impl
    def method(key, value):
        value = getattr(impl, 'normalize_' + key)(value)
        if key == 'co_denoise_cfg' and isinstance(value, dict):
            # The paired-latent loading stage only feeds training data; checkpoints do not record it.
            value = dict(value, paired_stage=None)
        return value
    for key in ('simple_wam_cfg', 'co_denoise_cfg', 'uas_input_mask_cfg'):
        if key not in switches or method(key, switches[key]) != method(key, args[key]):
            raise ValueError('Checkpoint/training method mismatch: ' + key)
    model = build_model(dict(pipeline=config), str(checkpoint), switches=switches)
    if model.pipe.co_denoise_cfg.get('visibility') != 'mutual':
        raise ValueError('Loaded pipeline is not mutual')
    if getattr(model.pipe, 'uas_input_mask_cfg', None) != switches['uas_input_mask_cfg']:
        raise ValueError('Loaded pipeline did not apply the trained UAS input mask')
    # No default head: each request must select its trained benchmark head.
    if model.pipe.dit.action_dit.head_real.active is not None:
        raise ValueError('Unexpected default benchmark head')
    for field in ('action_encoder_real', 'proprio_encoder'):
        bank = getattr(model.pipe.dit.action_dit, field)
        if not hasattr(bank, 'benchmark_encoders'): raise ValueError('Missing input encoder banks')
    if switches.get('benchmark_input_encoders', {}).get('enabled') is not True:
        raise ValueError('Missing benchmark input encoder metadata')
    model.pipe.eval()
    if model.pipe.dit.action_dit.ffn_mode != "dual":
        raise RuntimeError("Loaded model has no dual action branches")
    model.evaluation_training_config = training_config
    model.evaluation_model_contract = dict(method="g32_simple_wam_mutual",
        model_snapshot=str(snapshot), model_snapshot_sha256=snapshot_sha,
        strict_load=True, checkpoint_schema=schema, benchmark_heads=list(HEADS), benchmark_head_routes=HEAD_ROUTES, uas_input_mask=True)
    return model
