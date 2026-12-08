# SPDX-License-Identifier: Apache-2.0
"""Example post-training config: humanoid unitree g1.

Humanoid: Unitree G1 with two 7-DoF arms and two 6-DoF dexterous hands, head camera.
Recordings come in two widths, both supported in one dataset (the variant is picked per episode by the
width of observation.state):
  26-D  [left arm j1..j7, right arm j1..j7, left hand 6, right hand 6]                      upper body only
  44-D  [left arm 7, right arm 7, left leg 6, right leg 6, waist yaw, waist roll, waist pitch,
         root roll, root pitch, root yaw rate, left hand 6, right hand 6]                    whole body

Everything except EMBODIMENT is the same as configs/posttrain/example_lerobot.py; see that file
and docs/EXAMPLES.md.
"""
import os

# ============================================================================ EDIT
DATA_ROOT = os.environ.get('KAIROS_DATA', 'data/my_lerobot_dataset')
STATS_PATH = os.environ.get('KAIROS_STATS', 'data/my_lerobot_dataset/kairos_uas_stats.json')

_G1_UPPER = {
    'arm_joint.left': list(range(0, 7)), 'arm_joint.right': list(range(7, 14)),
    'dex_hand_joint.left': list(range(14, 20)), 'dex_hand_joint.right': list(range(20, 26)),
}
_G1_WHOLE = {
    'arm_joint.left': list(range(0, 7)), 'arm_joint.right': list(range(7, 14)),
    'leg_joint.left': list(range(14, 20)), 'leg_joint.right': list(range(20, 26)),
    'waist': [26, 28, 27],          # UAS waist order is yaw, pitch, roll; the recording stores yaw, roll, pitch
    'torso': [29, 30, 31],          # dataset-defined channels, described by torso_contract below
    'dex_hand_joint.left': list(range(32, 38)), 'dex_hand_joint.right': list(range(38, 44)),
}
_CAM = ['observation.images.cam_high_left']
EMBODIMENT = {
    26: dict(name='unitree_g1_dex', cameras=_CAM, arm_control_mode='joint',
             state={k: ('observation.state', v) for k, v in _G1_UPPER.items()},
             action={k: ('action', v) for k, v in _G1_UPPER.items()}),
    44: dict(name='unitree_g1_dex_wholebody', cameras=_CAM, arm_control_mode='joint',
             state={k: ('observation.state', v) for k, v in _G1_WHOLE.items()},
             action={k: ('action', v) for k, v in _G1_WHOLE.items()},
             torso_contract=dict(state='absolute root_roll, root_pitch, root_yaw_ang_vel',
                                 action='absolute root_roll, root_pitch, root_yaw_ang_vel',
                                 units='rad, rad, rad/s', frame='root')),
}

# Co-denoising with CD-LAM latent actions, as in pre-training (recommended; see docs/LATENTS.md). Prepare the
# latents with tools/extract_latents.py (writes <root>/kairos_latents/) and tools/compute_latent_stats.py.
# Quick start without latents: set CO_LATENT = None (action-only post-training). Co-denoising is then switched off
# and training and inference use only the UAS actions; this works, but the results are not optimal.
CO_LATENT = dict(
    subdir='kairos_latents',
    stats_path=os.environ.get('KAIROS_LATENT_STATS', 'data/my_lerobot_dataset/kairos_latents/latent_action_qstats.json'),
)

ACTION_HORIZON = 32          # predicted actions per chunk (multiple of 4 * VIDEO_ACTION_RATIO)
VIDEO_ACTION_RATIO = 4       # one video frame every 4 action frames (30 Hz data -> 7.5 Hz video)
MODEL_VIDEO_W, MODEL_VIDEO_H = 448, 256

NUM_GPUS = int(os.environ.get('WORLD_SIZE', '16'))   # total GPUs of the job
GLOBAL_BATCH = 256
MAX_STEPS = 15000
SAVE_STEPS = 1500            # step-N.safetensors + step-N-ema.safetensors
SAVE_STEPS_OPT = 1500        # full training state step-N/ (resume point, ~120 GB each)
LR = 5e-5
WARMUP_OPTIMIZER_STEPS = 250
EMA_DECAY, EMA_UPDATE_STEP = 0.999, 5
# ============================================================================ end of EDIT

PRETRAINED = os.environ.get('KAIROS_PRETRAINED', 'checkpoints/Kairos3.2-WAM-14B-Base/model.safetensors')
TEXT_ENCODER_PATH = os.environ.get('KAIROS_TEXT_ENCODER', 'checkpoints/Qwen3.5-9B')
VAE_PATH = os.environ.get('KAIROS_VAE', 'checkpoints/Wan2.2-TI2V-5B/Wan2.2_VAE.pth')

if GLOBAL_BATCH % NUM_GPUS:
    raise ValueError(f'GLOBAL_BATCH {GLOBAL_BATCH} is not divisible by {NUM_GPUS} GPUs')
video_batch_size = GLOBAL_BATCH // NUM_GPUS

# Physical clocks. The model uses FPS-aware RoPE, so these must describe the data truthfully.
ACTION_INPUT_FPS = None      # filled from the dataset below
VIDEO_FPS_ROPE_BASE_FPS = 16.0
ACTION_FPS_ROPE_BASE_FPS = 30.0
ACTION_ROPE_MODE = 'physical'
ACTION_START_FRAME_OFFSET = 1.0
VIDEO_TEMPORAL_COMPRESSION_FACTOR = 4.0
TEXT_DIM = 4096
QWEN35_9B_START_IDX = 97     # chat-template prefix length of Qwen3.5-9B

data = dict(train=dict(
    type='LeRobotPosttrainDataset', root=DATA_ROOT, embodiment=EMBODIMENT, stats_path=STATS_PATH,
    width=MODEL_VIDEO_W, height=MODEL_VIDEO_H, action_horizon=ACTION_HORIZON,
    video_action_ratio=VIDEO_ACTION_RATIO, task_balance='root', co_latent=CO_LATENT))

data_loader = dict(train=dict(
    type='DataLoader', batch_size=video_batch_size, drop_last=True,
    sampler=dict(type='DistributedWeightedSampler', shuffle=True, seed=42),
    num_workers=4, prefetch_factor=2, persistent_workers=True, pin_memory=True))

_SWA = ['SWA', 'SWA', 'DSWA', 'GATED'] * 8
pipeline = dict(
    type='DiffSynth_WanVideoPipeline',
    exec_mode='train',
    model_paths=f'["{VAE_PATH}"]',
    model_id_with_origin_paths=None,
    tokenizer_path=None,
    trainable_models='dit',
    pretrained_dit='',
    pipeline_type='WanVideoPipelineACE_3_1_Pre_WAM',
    pipeline_args=dict(
        loss_video_alpha=1.0,
        trainable_keys=None,
        load_dit_fn='strict_load',
        text_encoder_config=dict(type='Qwen3_5_TextEncoder', model_path=TEXT_ENCODER_PATH,
                                 prompt_template_encode_start_idx=QWEN35_9B_START_IDX,
                                 enable_thinking=False),   # chat template without thinking, as the released model
        use_offloaded_feature=False,
        fix_first_frame_bug=True,
        diff_smooth_loss_at_sample=False, diff_smooth_loss_at_gt=False, diff_smooth_loss_at_v3=False,
        diff_smooth_loss_topk=5, diff_smooth_loss_alpha_dynamic=False, diff_smooth_loss_alpha=0.05,
        cond_names=['ti2v', 'null2v'], cond_probs=[1.0, 0.0],
        fps_rope_cfg=dict(
            enabled=True, base_fps=VIDEO_FPS_ROPE_BASE_FPS, fps_key='vae_input_fps', require_for_video=True,
            action_enabled=True, action_fps_key='action_input_fps', action_fallback_fps_key='video_fps',
            action_base_fps=ACTION_FPS_ROPE_BASE_FPS, action_rope_mode=ACTION_ROPE_MODE,
            temporal_compression_factor=VIDEO_TEMPORAL_COMPRESSION_FACTOR,
            action_start_frame_offset=ACTION_START_FRAME_OFFSET, require_for_action=True, log_first_steps=10),
        dit_config=dict(
            dit_type='Simple_Multi_DIT_Wrapper',
            video_dit=dict(
                dit_type='ACEWorldDiT_3_1_Pre', pretrained_path=PRETRAINED, has_image_input=False,
                patch_size=[1, 2, 2], in_dim=48, dim=2560, ffn_dim=10240, freq_dim=256, text_dim=TEXT_DIM,
                out_dim=48, num_heads=20, num_layers=32, layers_settings=_SWA, eps=1e-6,
                seperated_timestep=True, require_clip_embedding=False, require_vae_embedding=False,
                fuse_vae_embedding_in_latents=True, attn_method='flex', dilated_lengths=[4],
                use_first_frame_cond=False, use_seq_parallel=False, use_tp_in_getaeddeltanet=False,
                use_tp_in_self_attn=False, attend_k0=False),
            action_dit=dict(
                dit_type='ACEWorldDiT_3_1_Pre', pretrained_path=PRETRAINED, pretrained_strict=False,
                has_image_input=False, patch_size=[1, 2, 2], in_dim=7, out_dim=7, attn_hidden_dim=2560,
                dim=1024, ffn_dim=4096, num_heads=20, num_layers=32, freq_dim=256, text_dim=TEXT_DIM,
                layers_settings=['FA'] * 32,
                action_head_cfg=dict(action_state_dim=256, action_dim=256, latent_action_dim=32, real_action_dim=256),
                ffn_mode='dual', eps=1e-6, seperated_timestep=False, require_clip_embedding=False,
                require_vae_embedding=False, fuse_vae_embedding_in_latents=False, attn_method='flex',
                dilated_lengths=[4], use_first_frame_cond=False, use_seq_parallel=False,
                use_tp_in_getaeddeltanet=False, use_tp_in_self_attn=False, attend_k0=False),
        ),
    ),
    lora_base_model=None, lora_target_modules='q,k,v,o,ffn.0,ffn.2', lora_rank=32, lora_checkpoint=None,
    use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False,
    extra_inputs='input_image', min_timestep_boundary=0.0, max_timestep_boundary=1.0, fsdp_shard_size=0,
)

trainer_cfg = dict(
    model_logger=dict(remove_prefix_in_ckpt='pipe.dit.'),
    optimizer=dict(type='AdamW', lr=LR, weight_decay=0, betas=(0.9, 0.95)),
    scheduler=dict(warmup_optimizer_steps=WARMUP_OPTIMIZER_STEPS),
    max_steps=MAX_STEPS, save_steps=SAVE_STEPS, save_steps_opt=SAVE_STEPS_OPT,
    overide_train_micro_batch_size_per_gpu=video_batch_size,
    gradient_accumulation_steps=1, find_unused_parameters=False,
    use_ema=True, ema_decay=EMA_DECAY, ema_update_step=EMA_UPDATE_STEP,
)

# Read by the inference policy (kairos/inference/policy.py) and the stats tool.
infer_cfg = dict(action_fps=None, fps_rope_base_fps=VIDEO_FPS_ROPE_BASE_FPS, action_rope_mode=ACTION_ROPE_MODE,
                 action_start_frame_offset=ACTION_START_FRAME_OFFSET)


def _dataset_fps(root):
    import json
    roots = root if isinstance(root, (list, tuple)) else [root]
    fps = {float(json.load(open(os.path.join(r, 'meta/info.json')))['fps']) for r in roots}
    if len(fps) != 1:
        raise ValueError(f'all dataset roots must share one fps, got {sorted(fps)}')
    return fps.pop()


_roots = DATA_ROOT if isinstance(DATA_ROOT, (list, tuple)) else [DATA_ROOT]
# Falls back to 30 fps only so the file can be loaded before the data exists (e.g. to read the model).
ACTION_INPUT_FPS = _dataset_fps(DATA_ROOT) if all(os.path.isdir(r) for r in _roots) else 30.0
infer_cfg['action_fps'] = ACTION_INPUT_FPS

# One-step video, co-denoising and the UAS input mask follow the released checkpoint's own record.
# importlib instead of an import statement: mmengine rewrites import statements in config files into lazy imports.
__import__('importlib').import_module('kairos.config_helpers').apply_pretrained_switches(pipeline, data['train'], PRETRAINED)
