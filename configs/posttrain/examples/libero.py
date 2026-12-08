# SPDX-License-Identifier: Apache-2.0
"""Example post-training config: libero.

One model for the four LIBERO suites (spatial, object, goal, 10) trained together, as in docs/EXAMPLES.md
("LIBERO"): KAIROS_DATA=root1,root2,root3,root4. With these settings (global batch 64, 15000 steps) the
step-15000 checkpoint reaches a 97.6% average closed-loop success rate (raw weights; EMA 97.2%), see the table in
docs/EXAMPLES.md. The run is not fully converged: it verifies that the post-training pipeline is set up correctly.

LIBERO / LIBERO-Plus (Franka Panda, robosuite OSC_POSE control). Run tools/convert_libero.py first: it turns
the recorded OSC increments into the absolute end-effector targets used below (docs/EXAMPLES.md, "LIBERO").

Columns after conversion:
  observation.eef_pose / action.eef_target   [x, y, z, qx, qy, qz, qw] in the robot base frame
  observation.gripper_open / action.gripper_open   openness, 0 = closed .. 1 = open
Cameras: agent view + wrist (published LeRobot sets: observation.images.image / wrist_image; LIBERO-Plus:
observation.images.front / wrist), 256 x 256 each -> one 512 x 256 canvas. 20 Hz data: 36-step chunks
(1.8 s) with one video frame every 3 action steps.

Besides EMBODIMENT, these settings differ from configs/posttrain/example_lerobot.py:
ACTION_HORIZON, VIDEO_ACTION_RATIO, MODEL_VIDEO_W, MODEL_VIDEO_H, DATA_ROOT, NUM_GPUS, GLOBAL_BATCH, SAVE_STEPS, SAVE_STEPS_OPT. See that file and docs/EXAMPLES.md.
"""
import os

# ============================================================================ EDIT
DATA_ROOT = os.environ.get('KAIROS_DATA', 'data/my_lerobot_dataset')
DATA_ROOT = DATA_ROOT.split(',') if ',' in DATA_ROOT else DATA_ROOT   # several roots: KAIROS_DATA=root1,root2,...
STATS_PATH = os.environ.get('KAIROS_STATS', 'data/my_lerobot_dataset/kairos_uas_stats.json')

EMBODIMENT = dict(
    name='libero_panda',
    cameras=['observation.images.image', 'observation.images.wrist_image'],   # LIBERO-Plus: front, wrist
    arm_control_mode='eef',
    quaternion_order='xyzw',
    # A single arm uses the left fields: end-effector pose slots 14-22, gripper slot 32.
    state={
        'eef_pose.left': ('observation.eef_pose', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left': ('observation.gripper_open', [0]),
    },
    action={
        'eef_pose.left': ('action.eef_target', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left': ('action.gripper_open', [0]),
    },
    gripper=dict(closed=0.0, open=1.0),   # already openness after tools/convert_libero.py
)

# Co-denoising with CD-LAM latent actions, as in pre-training (recommended; see docs/LATENTS.md). Prepare the
# latents with tools/extract_latents.py (writes <root>/kairos_latents/) and tools/compute_latent_stats.py.
# Quick start without latents: set CO_LATENT = None (action-only post-training). Co-denoising is then switched off
# and training and inference use only the UAS actions; this works, but the results are not optimal.
CO_LATENT = dict(
    subdir='kairos_latents',
    stats_path=os.environ.get('KAIROS_LATENT_STATS', 'data/my_lerobot_dataset/kairos_latents/latent_action_qstats.json'),
)

ACTION_HORIZON = 36          # 1.8 s of 20 Hz actions per chunk (multiple of 4 * VIDEO_ACTION_RATIO)
VIDEO_ACTION_RATIO = 3       # one video frame every 3 action frames (20 Hz data -> 6.67 Hz video)
MODEL_VIDEO_W, MODEL_VIDEO_H = 512, 256   # two 256 x 256 views side by side

NUM_GPUS = int(os.environ.get('WORLD_SIZE', '32'))   # total GPUs of the job (reference run: 4 nodes x 8 GPUs)
GLOBAL_BATCH = 64            # reference run: 2 per GPU on 32 GPUs; keep 64 on other GPU counts
MAX_STEPS = 15000
SAVE_STEPS = 1000            # step-N.safetensors + step-N-ema.safetensors
SAVE_STEPS_OPT = 3000        # full training state step-N/ (resume point, ~90 GB each)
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
