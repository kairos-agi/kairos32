import torch, warnings, glob, os, types, logging
import numpy as np
from PIL import Image
from einops import repeat, reduce
from typing import Optional, Union
from dataclasses import dataclass
from modelscope import snapshot_download
from einops import rearrange
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Optional
from typing_extensions import Literal
from apex.normalization.fused_layer_norm import FusedRMSNorm

from megatron.core import parallel_state

from ..fla_local.layers import GatedDeltaNet

from ..utils import BasePipeline, ModelConfig, PipelineUnit, PipelineUnitRunner
from ..models import ModelManager, load_state_dict
from ..models.wan_video_dit import WanModel, RMSNorm, sinusoidal_embedding_1d
from ..models.wan_video_dit_s2v import rope_precompute
from ..models.wan_video_text_encoder import WanTextEncoder, T5RelativeEmbedding, T5LayerNorm
from ..models.wan_video_text_encoder_qwenvl import QwenVLTextEncoder
from ..models.wan_video_vae import WanVideoVAE, RMS_norm, CausalConv3d, Upsample
from ..models.wan_video_image_encoder import WanImageEncoder
from ..models.wan_video_vace import VaceWanModel
from ..models.wan_video_motion_controller import WanMotionControllerModel
from ..schedulers.flow_match import FlowMatchScheduler
from ..prompters import WanPrompter
from ..vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear, WanAutoCastLayerNorm, QwenAutoCastRMSNorm
from ..lora import GeneralLoRALoader


from ..models.multi_dit_wrapper import (
    mot_pre_video_dit, mot_pre_action_dit,
    mot_post_video_dit, mot_post_action_dit,
    mot_dit_blocks_forward, mot_infer_pure_video_dit_once,
    mot_infer_pure_action_dit_once_with_video_cache,
    mot_infer_pure_action_dit_cache_once,
    mot_infer_pure_video_dit_once_with_action_cache,
    mot_infer_joint_video_action_dit_once,
    normalize_action_domain,
)

from ..models.multi_dit_wrapper_mask_utils import build_mot_attention_mask_info_dict_wrapper


import time
# from ..models.init_parameters import init_parameters
try:
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2RMSNorm
except ImportError:
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLRMSNorm as Qwen2RMSNorm,
    )

Qwen2_5_VLRMSNorm = Qwen2RMSNorm

from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLRotaryEmbedding,
    Qwen2_5_VisionRotaryEmbedding,
)
import torch.nn.functional as F
import torch.distributed as dist

_printed_msgs = set()
_logger = logging.getLogger(__name__)

def logging_once(msg):
    if msg not in _printed_msgs:
        print(msg, flush=True)
        _printed_msgs.add(msg)


def _summarize_tensor_finiteness(name: str, tensor: torch.Tensor) -> str:
    """Summarize tensor finiteness without raising on all-NaN or empty slices."""
    if not isinstance(tensor, torch.Tensor):
        return f"{name}: not-a-tensor={type(tensor).__name__}"
    try:
        tf = tensor.detach().float()
        finite_mask = torch.isfinite(tf)
        all_finite = bool(finite_mask.all().item())
        shape = tuple(tensor.shape)
        if all_finite:
            return (
                f"{name}: finite=True shape={shape} "
                f"min={tf.min().item():.4g} max={tf.max().item():.4g}"
            )
        finite_count = int(finite_mask.sum().item())
        total = tf.numel()
        if finite_count > 0:
            finite_vals = tf[finite_mask]
            min_v = finite_vals.min().item()
            max_v = finite_vals.max().item()
        else:
            min_v = max_v = float("nan")
        return (
            f"{name}: finite=False shape={shape} "
            f"finite_count={finite_count}/{total} "
            f"min_finite={min_v:.4g} max_finite={max_v:.4g}"
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics must not break training
        return f"{name}: summary_failed={type(exc).__name__}: {exc}"


def _log_nonfinite_video_branch(
    noise_pred: torch.Tensor,
    training_target: torch.Tensor,
    inputs: dict,
    timestep: torch.Tensor,
) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    parts = [
        f"[rank{rank}] non-finite values in video branch before loss reduction",
        _summarize_tensor_finiteness("noise_pred", noise_pred),
        _summarize_tensor_finiteness("training_target", training_target),
    ]
    input_latents = inputs.get("input_latents")
    if isinstance(input_latents, torch.Tensor):
        parts.append(_summarize_tensor_finiteness("input_latents", input_latents))
    try:
        if isinstance(timestep, torch.Tensor):
            ts = float(timestep.detach().float().mean().item())
        else:
            ts = float(timestep)
        parts.append(f"timestep={ts:.4g}")
    except Exception:
        parts.append("timestep=unavailable")
    _logger.warning(" | ".join(parts))


def normalize_wam_ar_cfg(wam_ar_cfg=None):
    cfg = dict(wam_ar_cfg or {})
    cfg.setdefault("enabled", False)
    cfg.setdefault("train_target_mode", "single_last")
    cfg.setdefault("video_frames_per_chunk", 8)
    cfg.setdefault("action_frames_per_chunk", 32)
    cfg.setdefault("robot_state_frames_per_chunk", cfg["action_frames_per_chunk"])
    cfg.setdefault("robot_state_mode", "target_start")
    cfg.setdefault("vae_time_compression", 4)
    cfg.setdefault("include_extra_first_frame", True)
    cfg.setdefault("num_chunks_min", 1)
    cfg.setdefault("num_chunks_max", 5)
    cfg.setdefault("sample_num_chunks", True)
    cfg.setdefault("force_ti2v", True)
    cfg.setdefault("max_history_chunks", None)
    return cfg


def normalize_wam_training_scheme(wam_training_scheme=None):
    cfg = dict(wam_training_scheme or {})
    explicit = cfg.get("_explicit", wam_training_scheme is not None)
    mode = cfg.get("mode", "joint_diffusion")
    if mode not in ("joint_diffusion", "action_condition"):
        raise ValueError(f"Unsupported wam_training_scheme mode: {mode}")

    def _get_nested(default, *keys):
        cur = cfg
        for key in keys:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    def _merge_dict(base, override):
        if not isinstance(override, dict):
            return dict(base)
        out = dict(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = _merge_dict(out[key], value)
            else:
                out[key] = value
        return out

    if mode == "joint_diffusion":
        resolved = dict(
            mode=mode,
            _explicit=explicit,
            streams=dict(
                video=dict(noise=True, clean_history=True, loss=True),
                action=dict(noise=True, loss=True, condition_timestep=None),
            ),
            visibility=dict(
                video_to_action="none",
                action_to_video="history",
                action_to_action="all",
            ),
            inference=dict(
                cache_provider="video",
                cache_consumer="action",
            ),
        )
    else:
        action_condition_timestep = float(
            cfg.get(
                "action_condition_timestep",
                _get_nested(0.0, "streams", "action", "condition_timestep"),
            )
        )
        resolved = dict(
            mode=mode,
            _explicit=explicit,
            streams=dict(
                video=dict(noise=True, clean_history=True, loss=True),
                action=dict(
                    noise=False,
                    loss=False,
                    condition_timestep=action_condition_timestep,
                ),
            ),
            visibility=dict(
                video_to_action="all",
                action_to_video="none",
                action_to_action="all",
            ),
            inference=dict(
                cache_provider="action",
                cache_consumer="video",
            ),
        )

    # Allow config to override mode defaults (e.g. video_to_action="all" in joint WAM).
    for key in ("streams", "visibility", "inference"):
        if key in cfg and isinstance(cfg[key], dict):
            resolved[key] = _merge_dict(resolved[key], cfg[key])

    visibility = resolved["visibility"]
    for key, allowed in (
        ("video_to_action", ("none", "all")),
        ("action_to_video", ("none", "history", "all")),
        ("action_to_action", ("all",)),
    ):
        value = visibility.get(key)
        if value not in allowed:
            raise ValueError(
                f"Unsupported wam_training_scheme.visibility.{key}={value!r}, "
                f"allowed={allowed}"
            )

    overrides = cfg.get("overrides", None)
    if overrides:
        raise ValueError("wam_training_scheme.overrides is reserved but not implemented yet.")
    return resolved


def normalize_simple_wam_cfg(cfg=None):
    """Simple-WAM one-step future video (https://zrporz.github.io/Simple-WAM-Web/).

    Follows the official LeapLabTHU/Simple-WAM (FastWAMJoint) recipe.
    Training (action batches only; video-only batches keep the original schedule): with
    probability `pure_noise_prob` the video timestep is the fully-noised endpoint, otherwise
    the original flow schedule. The pure-noise step keeps its video flow-matching loss with
    weight `pure_noise_video_loss_weight` (the scheduler's endpoint weight is 0), like
    `video_full_noise_loss_weight`. Action tokens attend all video tokens; history video
    still attends only history ("first_frame_causal"); video never attends action.
    Inference: future video stays Gaussian noise, the video DiT runs once at the noise
    endpoint and every action denoising step reuses that KV cache.
    """
    cfg = dict(cfg or {})
    out = dict(enabled=bool(cfg.pop('enabled', False)),
               pure_noise_prob=float(cfg.pop('pure_noise_prob', 0.5)),
               pure_noise_video_loss_weight=float(cfg.pop('pure_noise_video_loss_weight', 1.0)))
    if cfg:
        raise ValueError(f'Unknown simple_wam_cfg keys: {sorted(cfg)}')
    if not 0.0 <= out['pure_noise_prob'] <= 1.0:
        raise ValueError('simple_wam_cfg.pure_noise_prob must be in [0, 1]')
    if out['pure_noise_video_loss_weight'] < 0.0:
        raise ValueError('simple_wam_cfg.pure_noise_video_loss_weight must be non-negative')
    return out


def normalize_co_denoise_cfg(cfg=None):
    """Latent / UAS-action co-denoising for real (HandMesh, robot) action batches.

    Samples carrying a paired LAM latent append latent tokens to the UAS tokens; both share
    the action timestep. visibility: 'mutual' (UAS <-> latent) or 'uas_reads_latent'
    (UAS -> latent only). Samples without a pair are masked to plain UAS training.
    """
    cfg = dict(cfg or {})
    out = dict(enabled=bool(cfg.pop('enabled', False)),
               visibility=str(cfg.pop('visibility', 'mutual')),
               latent_loss_weight=float(cfg.pop('latent_loss_weight', 1.0)),
               infer_latent_horizon=cfg.pop('infer_latent_horizon', None),
               infer_latent_fps=cfg.pop('infer_latent_fps', None),
               # LoadPairedLatentAction stage used in training (not read by the model); kept
               # so evaluation rebuilds the same paired-latent loader
               paired_stage=cfg.pop('paired_stage', None))
    if cfg:
        raise ValueError(f'Unknown co_denoise_cfg keys: {sorted(cfg)}')
    if out['paired_stage'] is not None:
        out['paired_stage'] = dict(out['paired_stage'])
    if out['visibility'] not in ('mutual', 'uas_reads_latent'):
        raise ValueError("co_denoise_cfg.visibility must be 'mutual' or 'uas_reads_latent'")
    return out


def normalize_uas_input_mask_cfg(cfg=None):
    """Zero the UAS action diffusion INPUT on the slots the action loss masks out.

    UAS-256 is a shared action space: each embodiment activates only part of it (G1: 44 of
    256 slots) and the data pipeline keeps `robot_action` exactly 0 elsewhere. Training adds
    noise to the whole [B, T, 256] vector, so an inactive slot becomes pure noise
    (x_t = sigma * eps), and `action_encoder_real` = Linear(256, dim) mixes all 256 slots into
    every action token. Masking the loss only stops those slots being penalized; it does not
    stop them perturbing the active slots.

    Enabled, the inactive slots are zeroed in the diffusion input at training (right after
    add_noise) and at inference (the initial noise and after every solver step, because the
    model's prediction on unconstrained slots would otherwise re-introduce non-zero values).
    Real action domain only: the latent action space is dense and its mask is a per-frame
    mask, not a per-slot one.
    """
    cfg = dict(cfg or {})
    out = dict(enabled=bool(cfg.pop('enabled', False)))
    if cfg:
        raise ValueError(f'Unknown uas_input_mask_cfg keys: {sorted(cfg)}')
    return out


def smooth_tensors(x, dim, weights=[1.0, 1.0, 1.0]):
    assert len(weights) % 2 == 1
    assert len(weights) >= 1
    r = len(weights) // 2

    x_t = x.transpose(dim, -1)
    orig_shape = x_t.shape
    # flatten to (N, 1, L)
    x_ = x_t.reshape(-1, 1, x_t.size(-1))

    x_pad = F.pad(x_, pad=(r, r), mode="replicate")
    kernel = torch.as_tensor(weights, dtype=x.dtype, device=x.device) / sum(weights)
    kernel = kernel.view(1, 1, len(weights))

    y = F.conv1d(
        x_pad,
        kernel,
        padding=0,
        # groups=1,
    )
    out = y.reshape(orig_shape).transpose(dim, -1)
    return out


def get_topk_temporal_loss(latents, ref_latents= None, k = 1):
    """
    Temporal smoothness loss that only penalizes the top-K largest changes.
    
    Args:
        latents: [B, C, T, H, W] 
        k : int
    """

    # 2. differences between adjacent frames (velocity)
    diff = latents[:, :, 1:] - latents[:, :, :-1]

    # 3. per-pixel jump magnitude (error map)
    if ref_latents is None:
        frame_scores = torch.mean(diff ** 2, dim=[1,3,4])
    else:
        diff_ref = ref_latents[:, :, 1:] - ref_latents[:, :, :-1]
        frame_scores = torch.mean((diff -diff_ref ) ** 2, dim=[1,3,4])

    # 4. flatten all dimensions to find the global top-K
    flat_scores = frame_scores.view(-1)

    # print('frame_scores', frame_scores.shape)
    # print('flat_error', flat_scores.shape)

    # k=-1 means averaging all adjacent-frame errors.
    if k == -1:
        return torch.mean(flat_scores)

    # make sure k >= 1
    k = max(1, k)
    # 5. keep only the K largest jumps
    topk_values, topk_indices = torch.topk(flat_scores, k)
    
    if dist.get_rank() == 0:
        print('smooth loss | diff topk indexs: {}'.format(topk_indices))
    # 6. loss
    loss_topk = torch.mean(topk_values)
    return loss_topk

def get_topk_temporal_loss_v3(latents, ref_latents, k = 1):
    """
    Temporal smoothness loss that only penalizes the top-K largest changes.
    
    Args:
        latents: [B, C, T, H, W] 
        k : int
    """
    # 1. differences between adjacent frames (velocity)
    diff = latents[:, :, 1:] - latents[:, :, :-1]
    diff_ref = ref_latents[:, :, 1:] - ref_latents[:, :, :-1]

    # 2. flatten all dimensions to find the global top-K
    pred_frame_scores = torch.mean(diff ** 2, dim=[1,3,4])
    ref_frame_scores = torch.mean(diff_ref ** 2, dim=[1,3,4])
    
    B = latents.shape[0]

    curr_batch_loss = 0
    valid_bi_cnt = 0

    for bi in range(B):
        # per batch element
        curr_pred_frame_scores = pred_frame_scores[bi:bi+1].view(-1)
        curr_ref_frame_scores = ref_frame_scores[bi:bi+1].view(-1)

        # pred & gt top-k
        final_k = min(len(curr_pred_frame_scores), max(1, k))
        pred_topk_values, pred_topk_indices = torch.topk(curr_pred_frame_scores, final_k)
        ref_topk_values, ref_topk_indices = torch.topk(curr_ref_frame_scores, final_k)

        mask = torch.isin(pred_topk_indices, ref_topk_indices)
        pred_values_not_inter = pred_topk_values[~mask]

        if len(pred_values_not_inter) == 0:
            continue

        # 5. keep only the K largest jumps
        if dist.get_rank() == 0:
            print('smooth loss | diff topk indexs: {}'.format(pred_topk_indices[~mask]))
        # 6. loss
        loss_topk = torch.mean(pred_values_not_inter)
        curr_batch_loss += loss_topk
        valid_bi_cnt += 1

    if isinstance(curr_batch_loss, int):
        # all ~inter-index size is 0
        assert curr_batch_loss == 0
        curr_batch_loss = None

    if valid_bi_cnt > 0:
        curr_batch_loss = curr_batch_loss / valid_bi_cnt

    return curr_batch_loss


def compute_merged_final_loss(loss_A, loss_B, scale_factor=0.01):
    """
    loss_A: main loss
    loss_B: auxiliary loss
    scale_factor: magnitude ratio; 0.01 means B can be at most 1% of A
    """
    
    # 1. detach: only the values are used
    val_A = loss_A.detach()
    val_B = loss_B.detach()
    epsilon = 1e-8 # avoid division by zero
    
    # 2. the factor P that would enforce the ratio
    # strict_P * val_B = scale_factor * val_A  =>  strict_P = (scale * A) / B
    strict_P = (scale_factor * val_A) / (val_B + epsilon)
    
    # 3. take the smaller of 1.0 and strict_P
    # strict_P > 1 (B is small): P = 1
    # strict_P < 1 (B is too large): P = strict_P
    # P = torch.min(torch.tensor(1.0, dtype=loss_A.dtype, device=loss_A.device), strict_P)
    P = torch.min(torch.tensor(scale_factor, dtype=loss_A.dtype, device=loss_A.device), strict_P)
    
    # 4. combine the losses
    final_loss = loss_A + P * loss_B
    
    return final_loss, P


def broadcast_time_seed():
    seed_tensor = torch.tensor(int(time.time() * 1000),
                        dtype=torch.int64,
                        device=torch.cuda.current_device()
                    )

    dist.broadcast(seed_tensor, src=0)
    return int(seed_tensor.item())


def get_timestep_seed():
    kairos_timestep_seed_env = os.environ.get('KAIROS_TIMESTEP_SEED', 'rank_with_time').strip().lower()

    rank = torch.distributed.get_rank()
    if parallel_state.is_initialized():
        dp_rank = parallel_state.get_data_parallel_rank()
        seed_rank = dp_rank
    else:
        dp_rank = None
        seed_rank = rank

    if kairos_timestep_seed_env == 'none':
        # mode -1 : using no-seed  [not recommand]
        final_timestep_seed = None
        print(f'timestep-seed-mode: {kairos_timestep_seed_env} : seed={final_timestep_seed}')

    elif kairos_timestep_seed_env == 'rank_only':
        # mode -2 : ranks using diff seed(by rank) but non-random [for debug] 

        final_timestep_seed = seed_rank
        print(f'timestep-seed-mode:: {kairos_timestep_seed_env} : seed={final_timestep_seed}')

    elif kairos_timestep_seed_env == 'rank_with_time':
        # mode -3 : ranks using diff seed(by rank) with time [default]
        #   while resume, seed not same with last task        

        time_seed = broadcast_time_seed()
        final_timestep_seed = seed_rank + time_seed
        print(f'timestep-seed-mode:: {kairos_timestep_seed_env} : time_seed={time_seed}, rank_seed: {seed_rank} final_seed:{final_timestep_seed}')
    
    elif kairos_timestep_seed_env.startswith('manual_seed_'):
        # manual_seed_xx  [for debug] 
        manual_seed = kairos_timestep_seed_env.split('manual_seed_')[-1].strip()
        try:
            manual_seed = int(manual_seed)
        except:
            pass
        final_timestep_seed = manual_seed
        print(f'timestep-seed-mode:: {kairos_timestep_seed_env} final_seed:{final_timestep_seed} {type(final_timestep_seed)}')
    else:
        raise NotImplementedError()
    return final_timestep_seed


class WanVideoPipelineACE(BasePipeline):

    def __init__(self, device="cuda", torch_dtype=torch.bfloat16, tokenizer_path=None, text_encoder_config=dict()):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16, time_division_factor=4, time_division_remainder=1
        )
        self.text_encoder_config = text_encoder_config
        # self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True,
                                            exponential_shift=True, exponential_shift_mu=1.609)
        action_shift = float(os.environ.get('KAIROS_WAM_ACTION_SHIFT', '5'))
        self.action_shift = action_shift
        print(f'KAIROS_WAM_ACTION_SHIFT: {self.action_shift}')
        self.scheduler_action = FlowMatchScheduler(shift=self.action_shift, sigma_min=0.0, extra_one_step=True,
                                            exponential_shift=False, exponential_shift_mu=None)
        self.prompter =  None
        self.text_encoder: WanTextEncoder = None
        self.image_encoder: WanImageEncoder = None
        self.dit: WanModel = None
        self.dit2: WanModel = None
        self.vae: WanVideoVAE = None
        self.motion_controller: WanMotionControllerModel = None
        self.vace: VaceWanModel = None
        self.in_iteration_models = ("dit", "motion_controller", "vace")
        self.in_iteration_models_2 = ("dit2", "motion_controller", "vace")
        self.unit_runner = PipelineUnitRunner()
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_PromptEmbedder(),

            # kairos robot state encoder
            WanVideoUnit_RobotStateEncodeToContext(),

            WanVideoUnit_S2V(),
            WanVideoUnit_InputVideoEmbedder(),
            WanVideoUnit_ImageEmbedderVAE(),
            WanVideoUnit_ImageEmbedderCLIP(),
            WanVideoUnit_ImageEmbedderFused(),
            WanVideoUnit_FunControl(),
            WanVideoUnit_FunReference(),
            WanVideoUnit_FunCameraControl(),
            WanVideoUnit_SpeedControl(),
            WanVideoUnit_VACE(),
            WanVideoUnit_UnifiedSequenceParallel(),
            WanVideoUnit_TeaCache(),
            WanVideoUnit_CfgMerger(),
        ]
        self.post_units = [
            WanVideoPostUnit_S2V(),
        ]
        self.model_fn = model_fn_wan_video

        self.use_dpo = False
        self.ref_dit = None

        self.with_action_head = False
        self.loss_video_alpha = 1.0
        self.loss_action_alpha = 1.0
        self.wam_ar_cfg = normalize_wam_ar_cfg()
        self.wam_training_scheme = normalize_wam_training_scheme()
        self.simple_wam_cfg = normalize_simple_wam_cfg()
        self.co_denoise_cfg = normalize_co_denoise_cfg()
        self.uas_input_mask_cfg = normalize_uas_input_mask_cfg()
        self.multi_view_fm_loss_cfg = dict(enabled=False, reduction='global')
        # loss weight along the action sequence: index 0..T-1 grows linearly from start to end; equal when start == end
        self.action_step_weight_start = 1.0
        self.action_step_weight_end = 1.0

        # *******************************************************
        # timestep seed
        self.timestep_seed = get_timestep_seed()

        self.timestep_rng = None
        # end timestep seed
        # *******************************************************

    def load_lora(self, module, path, alpha=1):
        loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
        lora = load_state_dict(path, torch_dtype=self.torch_dtype, device=self.device)
        loader.load(module, lora, alpha=alpha)

    def training_loss(self, **inputs):
        multi_view_fm_loss_cfg = getattr(self, 'multi_view_fm_loss_cfg', {}) or {}
        multi_view_fm_enabled = bool(multi_view_fm_loss_cfg.get('enabled', False))
        multi_view_fm_regions = inputs.pop('multi_view_fm_regions', None)
        multi_view_fm_region_valid = inputs.pop('multi_view_fm_region_valid', None)
        multi_view_fm_canvas_hw = inputs.pop('multi_view_fm_canvas_hw', None)

        if self.vae2 is not None:
            # for transfer vae from 4*8*8 [pipe.vae2] to 4*6*16[pipe.vae]
            input_latents = inputs['input_latents']
            input_latents_2 = inputs['input_latents_2']


            x, grid_size = self.dit.video_dit.patchify(input_latents)
            x_2, grid_size_2 = self.dit.video_dit.patchify(input_latents_2, patch_embedding_2=True)

            latents_1 = rearrange(x, 'b (t h w) c -> b c t h w',t = grid_size[0],h=grid_size[1],w=grid_size[2])
            latents_2 = rearrange(x_2, 'b (t h w) c -> b c t h w',t = grid_size_2[0],h=grid_size_2[1],w=grid_size_2[2])

            b1,c1,t1,h1,w1 = latents_1.shape
            b2,c2,t2,h2,w2 = latents_2.shape
            assert b1 == b2 and t1 == t2 and c1 == c2
            assert w2 % w1 == 0
            assert h2 % h1 == 0
            w_ratio = w2 // w1
            h_ratio = h2 // h1

            latents_2_avg = torch.nn.functional.avg_pool3d(
                latents_2,
                kernel_size=(1, h_ratio, w_ratio),
                stride=(1, h_ratio, w_ratio),
            )
            vae_matched_loss = F.mse_loss(latents_2_avg.float(), latents_1.float())

            cos_similarity = F.cosine_similarity(
                    latents_2_avg.float().flatten(2),
                    latents_1.float().flatten(2),
                    dim=1
                    ).mean()
            
            rel_mse = (
                (latents_1.float() - latents_2_avg.float()).pow(2).mean()
                / latents_2_avg.float().pow(2).mean().clamp_min(1e-8)
            )
            norm_new = latents_1.flatten(2).norm(dim=1).mean()
            norm_old = latents_2_avg.flatten(2).norm(dim=1).mean().clamp_min(1e-8)
            norm_ratio = norm_new / norm_old


            if dist.get_rank() % 8 == 0:
                print('vae match loss: {:0.6f} || cos-similarity: {:0.4f} rel_mse: {:0.5f} norm_ratio: {:0.5f}'.format(vae_matched_loss.detach().item(), 
                                                                                                    cos_similarity.detach().item(),
                                                                                                    rel_mse.detach().item(),
                                                                                                    norm_ratio.detach().item(),
                                                                                                    ))
            if self.train_only_two_vae_match_loss:
                return vae_matched_loss
            

        wam_ar_sequential_inputs = inputs.pop('wam_ar_sequential_inputs', None)
        if wam_ar_sequential_inputs is not None:
            model_inputs = {
                key: inputs[key]
                for key in ['dit', 'motion_controller', 'vace']
                if key in inputs
            }
            losses = []
            for view_inputs in wam_ar_sequential_inputs:
                losses.append(self.training_loss(**model_inputs, **view_inputs))
            if len(losses) == 0:
                raise ValueError("wam_ar_sequential_inputs is empty")
            reduction = inputs.get('wam_ar_cfg', {}).get('sequential_loss_reduction', 'mean')
            if reduction == 'sum':
                return torch.stack(losses).sum()
            if reduction == 'mean':
                return torch.stack(losses).mean()
            raise ValueError(f"Invalid sequential_loss_reduction: {reduction}")

        diff_smooth_loss_at_sample = inputs.pop('diff_smooth_loss_at_sample', False)
        diff_smooth_loss_at_gt = inputs.pop('diff_smooth_loss_at_gt', False)
        diff_smooth_loss_alpha = inputs.pop('diff_smooth_loss_alpha', 0.05)
        diff_smooth_loss_alpha_dynamic = inputs.pop('diff_smooth_loss_alpha_dynamic', False)
        diff_smooth_loss_at_v3 = inputs.pop('diff_smooth_loss_at_v3', False)
        diff_smooth_loss_topk = inputs.pop('diff_smooth_loss_topk', 3)
        sample_data_domain = inputs.pop('sample_data_domain', None)

        fix_first_frame_bug = inputs.pop('fix_first_frame_bug', True)

        dpo_beta = inputs.pop('dpo_beta', 0.1)            

        # print(f'DBG : {diff_smooth_loss_at_sample} {diff_smooth_loss_at_gt} {diff_smooth_loss_alpha} {fix_first_frame_bug}')

        # *************************************************
        # video
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * self.scheduler.num_train_timesteps)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * self.scheduler.num_train_timesteps)

        bs, _, T, H, W = inputs["input_latents"].shape
        self.scheduler.set_timesteps(self.scheduler.num_train_timesteps, dynamic_shift_len=(H*W) // 4,
                                     training=True, num_frames=T)

        if self.timestep_rng is None:
            self.timestep_rng = torch.Generator(device='cpu')
            if self.timestep_seed:
                print(f'{dist.get_rank()} || using timestep seed : {self.timestep_seed}')
                self.timestep_rng.manual_seed(self.timestep_seed)            
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,), generator=self.timestep_rng)

        simple_wam = getattr(self, 'simple_wam_cfg', None) or normalize_simple_wam_cfg()
        simple_wam_active = simple_wam['enabled'] and inputs.get("robot_action", None) is not None
        self._simple_wam_pure_step = None
        self._simple_wam_pure_mask = None
        self._simple_wam_shared_timestep = None
        if simple_wam_active:
            # [sw-per-sample] Official Simple-WAM ('mixed'): one full-noise draw per sample.
            # Draw only when enabled so disabled runs keep their exact timestep RNG stream.
            pure = torch.rand(int(inputs["input_latents"].shape[0]), generator=self.timestep_rng) < simple_wam['pure_noise_prob']
            if bool(pure.all()):
                timestep_id = torch.argmax(self.scheduler.timesteps).reshape(1)  # whole batch at the endpoint
                self._simple_wam_pure_step = simple_wam['pure_noise_video_loss_weight']
            elif bool(pure.any()):
                self._simple_wam_pure_mask = pure

        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)

        if self._simple_wam_pure_mask is not None:
            # Mixed batch: drawn samples at the fully-noised endpoint, the rest at the shared timestep.
            pure = self._simple_wam_pure_mask.to(self.device)
            endpoint = self.scheduler.timesteps.max().reshape(1).to(dtype=self.torch_dtype, device=self.device)
            self._simple_wam_shared_timestep = timestep
            inputs["latents"] = torch.where(
                pure.view(-1, 1, 1, 1, 1),
                self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], endpoint),
                self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep))
            timestep = torch.where(pure, endpoint.expand(pure.shape[0]), timestep.expand(pure.shape[0]))  # [B]
        else:
            inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)

        if fix_first_frame_bug:
            if "first_frame_latents" in inputs:
                his_t = inputs["first_frame_latents"].shape[2]
                inputs["latents"][:, :, 0:his_t] = inputs["first_frame_latents"]
                inputs["latents"].contiguous()
        else:
            if dist.get_rank() == 0:
                print('has first_frame bug, please check !!!!')

        # *************************************************
        # action
        wam_training_scheme = normalize_wam_training_scheme(getattr(self, "wam_training_scheme", None))
        inputs["wam_training_scheme"] = wam_training_scheme
        action_scheme = wam_training_scheme["streams"]["action"]
        robot_action = inputs.get("robot_action", None)
        if robot_action is not None:
            max_timestep_boundary_action = int(inputs.get("max_timestep_boundary", 1) * self.scheduler_action.num_train_timesteps)
            min_timestep_boundary_action = int(inputs.get("min_timestep_boundary", 0) * self.scheduler_action.num_train_timesteps)
            self.scheduler_action.set_timesteps(self.scheduler_action.num_train_timesteps, shift=self.action_shift,
                                    training=True)

            if self.timestep_rng is None:
                self.timestep_rng = torch.Generator(device='cpu')
                if self.timestep_seed:
                    print(f'{dist.get_rank()} || using timestep seed : {self.timestep_seed}')
                    self.timestep_rng.manual_seed(self.timestep_seed)
            if action_scheme.get("noise", True):
                if getattr(self, 'action_timestep_id_follow_video', False):
                    # reuse the video timestep index so both streams denoise in step
                    timestep_id_action = timestep_id
                else:
                    timestep_id_action = torch.randint(min_timestep_boundary_action, max_timestep_boundary_action, (1,), generator=self.timestep_rng)
                timestep_action = self.scheduler_action.timesteps[timestep_id_action].to(dtype=self.torch_dtype, device=self.device)
                action_latents = self.scheduler_action.add_noise(inputs["robot_action"], inputs["noise_action"], timestep_action)
                if self._uas_input_mask_enabled(inputs.get('action_domain')):
                    # add_noise turned every inactive UAS-256 slot into pure noise; zero them
                    # so Linear(256, dim) cannot mix them into the action tokens. The loss
                    # target is untouched: those slots are already masked out of the loss.
                    action_latents = self._apply_uas_input_mask(
                        action_latents, inputs.get("robot_action_mask"), 'this training batch')
                inputs["action_latents"] = action_latents
                training_target_action = self.scheduler_action.training_target(inputs["robot_action"], inputs["noise_action"], timestep_action)
            else:
                condition_timestep = float(action_scheme.get("condition_timestep") or 0.0)
                timestep_action = torch.tensor([condition_timestep], dtype=self.torch_dtype, device=self.device)
                action_latents = inputs["robot_action"].to(dtype=self.torch_dtype, device=self.device)
                robot_action_mask = inputs.get("robot_action_mask", None)
                if robot_action_mask is not None:
                    action_latents = action_latents * robot_action_mask.to(device=self.device, dtype=action_latents.dtype)
                inputs["action_latents"] = action_latents
                training_target_action = None
        else:
            timestep_action = None
            training_target_action = None

        # co-denoise: noisy paired latent tokens share timestep_action with the UAS tokens
        co_cfg = getattr(self, 'co_denoise_cfg', None) or normalize_co_denoise_cfg()
        co_latent = inputs.pop("co_latent_action", None)
        co_valid = inputs.pop("co_latent_valid", None)
        co_latent_mask = inputs.pop("co_latent_mask", None)
        co_latent_fps = inputs.pop("co_latent_fps", None)
        co_active = False
        co_real_step = co_cfg['enabled'] and robot_action is not None and normalize_action_domain(
            inputs.get('action_domain'), getattr(self.dit.action_dit, 'default_action_domain', 'real')) == 'real'
        if co_real_step:
            if co_latent is None or co_valid is None:
                raise ValueError('co-denoise is enabled but this real-action batch carries no co_latent_* '
                                 'fields: every real-action pipeline must run LoadPairedLatentAction')
            co_valid = torch.as_tensor(co_valid).reshape(-1).bool()
            # A batch with no paired sample is exactly UAS-only training (latent would be masked).
            co_active = bool(co_valid.any())
            co_loss_scale = None
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                # ZeRO reduces gradients through per-parameter hooks, so every rank must run the
                # latent branch in the same steps (the domain is already global per step). Decide
                # on the whole DP group; a rank without pairs appends zero latent tokens that its
                # UAS cannot read (co_valid all False) and adds an exactly-zero latent loss.
                # The global pair count also normalizes the latent loss per pair over the whole
                # batch (DP averages gradients over ranks), independent of which rank holds pairs.
                count = torch.tensor([float(co_valid.sum())], device=self.device)
                dist.all_reduce(count, op=dist.ReduceOp.SUM)
                co_active = bool(count.item() > 0)
                if co_active:
                    co_loss_scale = dist.get_world_size() / count.item()
            if co_active and not action_scheme.get("noise", True):
                raise ValueError("co-denoise requires a noised action stream")
        if co_active:
            co_latent = co_latent.to(dtype=self.torch_dtype, device=self.device)
            co_noise = torch.randn_like(co_latent)
            inputs["co_latent_tokens"] = self.scheduler_action.add_noise(co_latent, co_noise, timestep_action)
            training_target_co = self.scheduler_action.training_target(co_latent, co_noise, timestep_action)
            inputs["co_valid"] = tuple(bool(v) for v in co_valid.tolist())
            inputs["co_visibility"] = co_cfg['visibility']
            if co_latent_fps is not None:
                inputs["co_latent_fps"] = co_latent_fps
        if simple_wam_active:
            inputs["action_attend_video_mode_override"] = "all_history_causal"

        # ******************************************************
        # debug code
        if not hasattr(self, 'call_count'):
            self.call_count = 0
        if self.call_count % 1 == 0:
            # solve multi-gpu sync error (NCCL timeout)
            if torch.distributed.is_initialized():
                # print('barrier sync ranks at {} {} : {}'.format(torch.distributed.get_rank(),self.call_count, time.time()))
                torch.cuda.synchronize()
                # t0 = time.time()
                # torch.distributed.barrier()
                torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
                # t1 = time.time()
                # dura = t1 - t0
                pass
                # print('[ [rank {}] call_count: {}  barrier :{:0.4f} ]'.format(torch.distributed.get_rank(), self.call_count, dura))
        self.call_count += 1
        # debug code
        # ******************************************************

        noise_pred, noise_pred_action = self.model_fn(**inputs, timestep=timestep, timestep_action=timestep_action)
        noise_pred_co = None
        if co_active:
            noise_pred_action, noise_pred_co = noise_pred_action

        # ******************************************************
        # video loss

        if self.use_dpo:
            with torch.no_grad():
                inputs['dit'] = self.ref_dit
                noise_pred_ref = self.model_fn(**inputs, timestep=timestep)
            data_dpo_flags = inputs['data_dpo_flags']

        b,c,t,h,w = noise_pred.shape
        using_smooth_loss = t > 1

        if diff_smooth_loss_at_sample and using_smooth_loss:
            pred_sample = noise_pred.float() - training_target.float()
            if self.use_dpo:
                pred_sample = pred_sample[data_dpo_flags]
            diff_smooth_loss_s = get_topk_temporal_loss(pred_sample, ref_latents=None , k=diff_smooth_loss_topk)

        if diff_smooth_loss_at_gt and using_smooth_loss:
            pred_sample = noise_pred.float() - training_target.float()
            ref_sample = inputs["input_latents"]
            if self.use_dpo:
                pred_sample = pred_sample[data_dpo_flags]
                ref_sample = ref_sample[data_dpo_flags]
            diff_smooth_loss_gt = get_topk_temporal_loss(pred_sample, ref_latents= ref_sample, k=diff_smooth_loss_topk)

        if diff_smooth_loss_at_v3 and using_smooth_loss:
            pred_sample = noise_pred.float() - training_target.float()
            ref_sample = inputs["input_latents"]
            if self.use_dpo:
                pred_sample = pred_sample[data_dpo_flags]
                ref_sample = ref_sample[data_dpo_flags]
            diff_smooth_loss_v3 = get_topk_temporal_loss_v3(pred_sample, ref_latents= ref_sample, k=diff_smooth_loss_topk)
            if diff_smooth_loss_v3 is None:
                using_smooth_loss = False

        if fix_first_frame_bug:
            if "first_frame_latents" in inputs:
                his_t = inputs["first_frame_latents"].shape[2]
                noise_pred = noise_pred[:, :, his_t:].contiguous()
                training_target = training_target[:, :, his_t:].contiguous()
                if self.use_dpo:
                    noise_pred_ref = noise_pred_ref[:, :, his_t:].contiguous()

        if not torch.isfinite(noise_pred).all() or not torch.isfinite(training_target).all():
            _log_nonfinite_video_branch(noise_pred, training_target, inputs, timestep)

        if not self.use_dpo:
            video_weight = self._video_loss_weight(timestep)
            per_sample_weight = torch.is_tensor(video_weight) and int(video_weight.numel()) > 1  # Simple-WAM mixed batch
            if per_sample_weight:
                video_weight = video_weight.to(device=noise_pred.device, dtype=torch.float32)
            video_mask = inputs.get('video_mask', None) # [B,T-raw + 1]
            if video_mask is not None:
                logging_once('loss compute with video mask')
                assert inputs["first_frame_latents"] is not None
                video_loss_token = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float(), reduction='none').mean(dim=[1,3,4]) # [B,C,T,H,W] -> [B,T]
                his_t = inputs["first_frame_latents"].shape[2]
                his_t_raw = (his_t - 1) * 4 + 1

                video_mask = video_mask[:, his_t_raw:]
                assert video_mask.shape[1] % 4 == 0
                assert video_mask.shape[1] // 4 == video_loss_token.shape[1]

                video_mask = video_mask.view(video_mask.shape[0], -1, 4).all(dim=2).to(video_loss_token.device) # [B,T-raw] -> [B,T-encoded]
                valid_sum = video_mask.sum(dim=1).clamp(min=1.0)
                loss = (video_loss_token * video_mask).sum(dim=1) / valid_sum  # [B]
                loss = (loss * video_weight).mean() if per_sample_weight else loss.mean()
            else:
                if (
                    multi_view_fm_enabled
                    and str(multi_view_fm_loss_cfg.get('reduction', 'global')) == 'per_view_mean'
                    and multi_view_fm_regions is not None
                ):
                    if per_sample_weight:
                        raise NotImplementedError('per-sample video weights with the per_view_mean multi-view loss')
                    loss, view_count = self._multi_view_fm_loss(
                        noise_pred, training_target, multi_view_fm_regions,
                        multi_view_fm_region_valid, multi_view_fm_canvas_hw,
                    )
                elif per_sample_weight:
                    loss = (torch.nn.functional.mse_loss(noise_pred.float(), training_target.float(), reduction='none')
                            .mean(dim=(1, 2, 3, 4)) * video_weight).mean()
                else:
                    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
            if not per_sample_weight:
                loss = loss * video_weight
        else:
            # data_dpo_flags = inputs['data_dpo_flags']
            assert (data_dpo_flags == 1).sum() == (data_dpo_flags == 0).sum()
            policy_loss_B = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float(), reduction='none').sum(dim=[1,2,3,4])
            policy_loss_B = policy_loss_B * self.scheduler.training_weight(timestep)

            policy_loss_chosen = policy_loss_B[data_dpo_flags]
            policy_loss_rejected = policy_loss_B[~data_dpo_flags]
            policy_loss_diff = policy_loss_chosen - policy_loss_rejected

            with torch.no_grad():
                ref_loss_B = torch.nn.functional.mse_loss(noise_pred_ref.float(), training_target.float(), reduction='none').sum(dim=[1,2,3,4])
                ref_loss_B = ref_loss_B * self.scheduler.training_weight(timestep)

                ref_loss_chosen = ref_loss_B[data_dpo_flags]
                ref_loss_rejected = ref_loss_B[~data_dpo_flags]
                ref_loss_diff = ref_loss_chosen - ref_loss_rejected

            scale_term = -0.5 * dpo_beta
            loss_diff_diff = (policy_loss_diff - ref_loss_diff)
            inside_term = scale_term * loss_diff_diff
            loss = -1 * F.logsigmoid(inside_term).mean()
            print(f'dpo inside_term : {inside_term.mean():0.5f} loss_diff_diff: {loss_diff_diff.mean():0.5f}')

        if diff_smooth_loss_at_sample and using_smooth_loss:
            if not diff_smooth_loss_alpha_dynamic:
                # fix ratio
                loss_merged = loss + diff_smooth_loss_alpha * diff_smooth_loss_s
                if dist.get_rank() == 0:
                    print(f'loss: {loss:0.4f} diff_smooth_loss_s:{diff_smooth_loss_s:0.4f} alpha: {diff_smooth_loss_alpha}')
            else:
                # dynamic ratiio
                loss_merged, alpha = compute_merged_final_loss(loss, diff_smooth_loss_s, diff_smooth_loss_alpha)
                if dist.get_rank() == 0:
                    print(f'loss: {loss:0.4f} diff_smooth_loss_s:{diff_smooth_loss_s:0.4f} alpha: {alpha}')

            loss = loss_merged

        elif diff_smooth_loss_at_gt and using_smooth_loss:
            if not diff_smooth_loss_alpha_dynamic:
                # fix ratio
                loss_merged = loss + diff_smooth_loss_alpha * diff_smooth_loss_gt
                if dist.get_rank() == 0:
                    print(f'loss: {loss:0.4f} diff_smooth_loss_gt:{diff_smooth_loss_gt:0.4f} alpha: {diff_smooth_loss_alpha}')
            else:
                # dynamic ratiio
                loss_merged, alpha = compute_merged_final_loss(loss, diff_smooth_loss_gt, diff_smooth_loss_alpha)
                if dist.get_rank() == 0:
                    print(f'loss: {loss:0.4f} diff_smooth_loss_gt:{diff_smooth_loss_gt:0.4f} {alpha}')
            loss = loss_merged
        elif diff_smooth_loss_at_v3 and using_smooth_loss:
            if not diff_smooth_loss_alpha_dynamic:
                # fix ratio
                loss_merged = loss + diff_smooth_loss_alpha * diff_smooth_loss_v3
                if dist.get_rank() == 0:
                    print(f'loss: {loss:0.4f} diff_smooth_loss_v3:{diff_smooth_loss_v3:0.4f} alpha: {diff_smooth_loss_alpha}')
            else:
                # dynamic ratiio
                loss_merged, alpha = compute_merged_final_loss(loss, diff_smooth_loss_v3, diff_smooth_loss_alpha)
                if dist.get_rank() == 0:
                    print(f'loss: {loss:0.4f} diff_smooth_loss_v3:{diff_smooth_loss_v3:0.4f} {alpha}')
            loss = loss_merged
        else:
            pass

        loss_video = loss
        video_robot_loss, video_ego_loss = self._video_domain_log_losses(
            loss_video, noise_pred, training_target, timestep, sample_data_domain
        )

        # ******************************************************
        # action loss
        if robot_action is not None and action_scheme.get("loss", True):
            
            robot_action_mask = inputs.get('robot_action_mask', None)
            action_dim_weight = self.dit.action_dit.action_dim_weight.float()
            if getattr(self.dit.action_dit, 'ffn_mode', 'single') == 'dual':
                domain = normalize_action_domain(
                    inputs.get('action_domain'), self.dit.action_dit.default_action_domain
                )
                if domain == 'latent':
                    action_dim_weight = self.dit.action_dit.action_dim_weight_latent.float()
            action_loss_token = F.mse_loss(noise_pred_action.float(), training_target_action.float(), reduction="none")

            # drop inactive dimensions with this batch's robot_action_mask; average over D
            _B,_T,_D = robot_action_mask.shape
            dynamic_action_dim_weight = action_dim_weight.repeat(_B, _T, 1) * robot_action_mask
            dynamic_action_dim_weight = dynamic_action_dim_weight / (dynamic_action_dim_weight.sum(dim=-1, keepdim=True) + 1e-6)

            # 1. weighted element-wise loss
            # action_loss_token: [B, T, D]
            # action_dim_weight: [1, 1, D]
            # dynamic_action_dim_weight: [B, T, D]
            # robot_action_mask: [B, T, D]
            weighted_loss = action_loss_token * dynamic_action_dim_weight # robot_action_mask already use in dynamic_action_dim_weight

            valid_frames = (robot_action_mask.sum(dim=-1) > 0).to(weighted_loss.dtype)  # [B, T]

            # linear weight over T: w_t = linspace(start, end, T), summed over valid steps only
            if self.action_step_weight_start != self.action_step_weight_end:
                time_w = torch.linspace(
                    self.action_step_weight_start,
                    self.action_step_weight_end,
                    steps=_T,
                    device=weighted_loss.device,
                    dtype=weighted_loss.dtype,
                )
                time_w_eff = time_w.unsqueeze(0) * valid_frames  # [B, T]
                weighted_loss = weighted_loss * time_w_eff.unsqueeze(-1)
                denom = time_w_eff.sum(dim=-1) + 1e-6
            else:
                denom = valid_frames.sum(dim=-1) + 1e-6

            loss_per_sample = weighted_loss.sum(dim=(1, 2))  # [B]
            sample_avg_loss = loss_per_sample / denom

            valid_samples = (denom > 1e-6).to(sample_avg_loss.dtype)
            action_loss_per_sample = sample_avg_loss * valid_samples

            action_weight = self.scheduler_action.training_weight(timestep_action).to(
                action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
            )
            weighted_action_loss = action_loss_per_sample * action_weight
            loss_action = weighted_action_loss.sum() / (valid_samples.sum() + 1e-6)

            loss_total = self.loss_video_alpha * loss_video + self.loss_action_alpha * loss_action
            loss_co = None
            if co_active:
                loss_co, loss_co_log = self._co_latent_loss(noise_pred_co, training_target_co, co_valid,
                                                            co_latent_mask, timestep_action, co_loss_scale)
                loss_total = loss_total + co_cfg['latent_loss_weight'] * loss_co
            self.last_loss_metrics = {
                'raw_video_loss': loss_video.detach(),
                'raw_action_loss': loss_action.detach(),
                'raw_video_robot_loss': video_robot_loss,
                'raw_video_ego_loss': video_ego_loss,
                'loss_total': loss_total.detach(),
            }
            if loss_co is not None:
                self.last_loss_metrics['raw_co_latent_loss'] = loss_co_log.detach()
                self.last_loss_metrics['co_paired_ratio'] = co_valid.float().mean().detach()
            if simple_wam_active:
                # fraction of the batch's samples at the fully-noised endpoint
                mask = self._simple_wam_pure_mask
                self.last_loss_metrics['simple_wam_pure_noise'] = (
                    mask.float().mean() if mask is not None
                    else torch.tensor(0.0 if self._simple_wam_pure_step is None else 1.0))
            if dist.get_rank() == 0:
                print(f'loss_total: {loss_total:0.4f} loss_video: {loss_video:0.4f} loss_action: {loss_action:0.4f} loss_video_alpha: {self.loss_video_alpha} loss_action_alpha: {self.loss_action_alpha} raw_action_loss_per_sample: {action_loss_per_sample.mean():0.4f} raw_action_weight: {action_weight.mean():0.4f}'
                      + (f' loss_co_latent: {loss_co_log:0.4f}' if loss_co is not None else ''))
        else:
            mode2_weight = float(
                inputs.get(
                    "video_only_loss_weight",
                    getattr(self, "video_only_loss_weight", 1.0),
                )
            )
            loss_total = mode2_weight * loss_video
            self.last_loss_metrics = {
                'raw_video_loss': loss_video.detach(),
                'raw_action_loss': torch.tensor(0.0, device=loss_video.device),
                'raw_video_robot_loss': video_robot_loss,
                'raw_video_ego_loss': video_ego_loss,
                'loss_total': loss_total.detach(),
            }
            if dist.get_rank() == 0:
                print(f'loss_total: {loss_total:0.4f} loss_video: {loss_video:0.4f} mode2_weight: {mode2_weight:0.2f} action_loss: disabled (mode2/video-only)')

        if self.vae2 is not None:
            loss_total = loss_total + vae_matched_loss

        return loss_total

    def _video_loss_weight(self, timestep):
        """Flow-matching video weight; Simple-WAM pure-noise steps use their own weight."""
        mask = getattr(self, '_simple_wam_pure_mask', None)
        if mask is not None:
            # Simple-WAM mixed batch [B]: pure-noise weight for drawn samples, the scheduler weight otherwise.
            shared = torch.as_tensor(self.scheduler.training_weight(self._simple_wam_shared_timestep),
                                     dtype=torch.float32).reshape(())
            pure_w = float((getattr(self, 'simple_wam_cfg', None) or normalize_simple_wam_cfg())['pure_noise_video_loss_weight'])
            return torch.where(mask.cpu(), torch.full((mask.shape[0],), pure_w), shared.expand(mask.shape[0]))
        weight = self.scheduler.training_weight(timestep)
        pure = getattr(self, '_simple_wam_pure_step', None)
        if pure is not None:
            weight = torch.full_like(torch.as_tensor(weight, dtype=torch.float32), float(pure))
        return weight

    def _co_latent_loss(self, pred, target, valid, mask, timestep_action, global_scale=None):
        """Same reduction as the latent stream: dim-weighted MSE, per-sample mean over
        valid frames, flow-matching weight, mean over samples that carry a pair.

        Returns (loss to optimize, local per-pair mean for logging). With ``global_scale``
        (= DP world size / global pair count) the optimized loss is the local pair sum times
        that scale, so after DP gradient averaging it is the mean over every pair in the
        global batch; ranks without pairs contribute an exact, graph-connected zero.
        """
        loss_token = F.mse_loss(pred.float(), target.float(), reduction="none")  # [B, T, 32]
        B, T, D = loss_token.shape
        if mask is None:
            mask = torch.ones_like(loss_token, dtype=torch.bool)
        mask = mask.to(device=loss_token.device).bool()
        if mask.dim() == 2:
            mask = mask.unsqueeze(-1).expand(B, T, D)
        valid = valid.to(device=loss_token.device).bool()
        mask = mask & valid.view(B, 1, 1)
        dim_w = self.dit.action_dit.action_dim_weight_latent.float().to(loss_token.device)
        w = dim_w.expand(B, T, D) * mask
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-6)
        frames = (mask.sum(dim=-1) > 0).to(loss_token.dtype)
        if self.action_step_weight_start != self.action_step_weight_end:
            time_w = torch.linspace(self.action_step_weight_start, self.action_step_weight_end,
                                    steps=T, device=loss_token.device, dtype=loss_token.dtype)
            time_w_eff = time_w.unsqueeze(0) * frames
            w = w * time_w_eff.unsqueeze(-1)
            denom = time_w_eff.sum(dim=-1) + 1e-6
        else:
            denom = frames.sum(dim=-1) + 1e-6
        per_sample = (loss_token * w).sum(dim=(1, 2)) / denom
        used = (frames.sum(dim=-1) > 0).to(per_sample.dtype)
        weight = self.scheduler_action.training_weight(timestep_action).to(per_sample.device, per_sample.dtype)
        pair_sum = (per_sample * used * weight).sum()
        local_mean = pair_sum / (used.sum() + 1e-6)
        if global_scale is None:
            return local_mean, local_mean
        return pair_sum * global_scale, local_mean

    def _video_domain_log_losses(
        self, loss_video, noise_pred, training_target, timestep, domains
    ):
        """Split the logged video loss into robot and ego sample means.

        A single-domain batch keeps the training video loss, including its
        weight. A mixed video-only batch averages the per-sample MSE inside
        each domain. The backward loss is unchanged.
        """
        if isinstance(domains, str):
            domains = [domains]
        labels = []
        for item in domains or []:
            text = str(item).strip().lower().replace("-", "_").replace(" ", "_")
            if text in {"ego", "handmesh", "handmesh_real", "hand_mesh",
                        "ego_wholebody_real", "ego_wholebody"}:
                labels.append("ego")
            elif text in {"robot", "robot_real", "real_robot", "real"}:
                labels.append("robot")
            else:
                labels.append("")
        known = {label for label in labels if label}
        if (
            len(known) == 1
            and labels
            and all(label in {next(iter(known)), ""} for label in labels)
        ):
            value = loss_video.detach()
            if next(iter(known)) == "robot":
                return value, None
            return None, value
        if (
            len(known) < 2
            or self.use_dpo
            or noise_pred.shape[0] != len(labels)
        ):
            return None, None
        with torch.no_grad():
            per_sample = torch.nn.functional.mse_loss(
                noise_pred.float(), training_target.float(), reduction="none"
            ).mean(dim=(1, 2, 3, 4))
            weight = self._video_loss_weight(timestep).detach().to(
                device=per_sample.device, dtype=per_sample.dtype
            )
            if int(weight.numel()) == 1:
                per_sample = per_sample * weight
            elif int(weight.numel()) == int(per_sample.numel()):
                per_sample = per_sample * weight.reshape(-1)
            else:
                per_sample = per_sample * weight.float().mean()

            def _mean(name):
                idx = [i for i, label in enumerate(labels) if label == name]
                if not idx:
                    return None
                return per_sample[idx].mean()

            return _mean("robot"), _mean("ego")

    @staticmethod
    def _multi_view_fm_loss(noise_pred, training_target, regions, valid, canvas_hw):
        """Average latent MSE per valid view, then average views and samples."""
        if noise_pred.shape != training_target.shape:
            raise ValueError('noise_pred and training_target must have identical shapes')
        batch_size, _, _, latent_h, latent_w = noise_pred.shape
        regions = torch.as_tensor(regions, device=noise_pred.device)
        valid = torch.as_tensor(valid, device=noise_pred.device).bool()
        canvas_hw = torch.as_tensor(canvas_hw, device=noise_pred.device)
        if regions.ndim == 2:
            regions = regions.unsqueeze(0)
        if valid.ndim == 1:
            valid = valid.unsqueeze(0)
        if canvas_hw.ndim == 1:
            canvas_hw = canvas_hw.unsqueeze(0)
        if regions.shape[0] != batch_size or valid.shape[0] != batch_size:
            raise ValueError('multi-view FM metadata batch size does not match predictions')
        squared_error = (noise_pred.float() - training_target.float()).pow(2)
        sample_losses = []
        count_values = []
        for batch_idx in range(batch_size):
            canvas_h = max(float(canvas_hw[batch_idx, 0].item()), 1.0)
            canvas_w = max(float(canvas_hw[batch_idx, 1].item()), 1.0)
            view_losses = []
            for view_idx in range(min(regions.shape[1], valid.shape[1])):
                if not bool(valid[batch_idx, view_idx].item()):
                    continue
                y0, y1, x0, x1 = [int(value) for value in regions[batch_idx, view_idx].tolist()]
                y0 = max(0, min(latent_h, int(round(y0 * latent_h / canvas_h))))
                y1 = max(0, min(latent_h, int(round(y1 * latent_h / canvas_h))))
                x0 = max(0, min(latent_w, int(round(x0 * latent_w / canvas_w))))
                x1 = max(0, min(latent_w, int(round(x1 * latent_w / canvas_w))))
                if y1 <= y0 or x1 <= x0:
                    continue
                view_losses.append(squared_error[batch_idx, :, :, y0:y1, x0:x1].mean())
            if not view_losses:
                sample_losses.append(squared_error[batch_idx].sum() * 0.0)
                count_values.append(0.0)
                continue
            sample_losses.append(torch.stack(view_losses).mean())
            count_values.append(float(len(view_losses)))
        return torch.stack(sample_losses).mean(), noise_pred.new_tensor(count_values).mean()

    def enable_vram_management_for_prompter(self, num_persistent_param_in_dit=None, vram_limit=None, vram_buffer=0.5):
        if num_persistent_param_in_dit is not None:
            vram_limit = None
        else:
            if vram_limit is None:
                vram_limit = self.get_vram()
            vram_limit = vram_limit - vram_buffer
        if self.prompter is not None and self.text_encoder_config:
            # handle qwen text encoder
            dtype = next(iter(self.prompter.parameters())).dtype
            enable_vram_management(
                self.prompter,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.Embedding: AutoWrappedModule,

                    Qwen2RMSNorm: QwenAutoCastRMSNorm,
                    Qwen2_5_VLRotaryEmbedding: AutoWrappedModule,
                    Qwen2_5_VisionRotaryEmbedding: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        print(f"enable_vram_management_for_prompter")

        if self.vae is not None:
            dtype = next(iter(self.vae.parameters())).dtype
            enable_vram_management(
                self.vae,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    RMS_norm: AutoWrappedModule,
                    CausalConv3d: AutoWrappedModule,
                    Upsample: AutoWrappedModule,
                    torch.nn.SiLU: AutoWrappedModule,
                    torch.nn.Dropout: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=self.device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
        print(f"enable_vram_management_for_vae")

    def enable_vram_management(self, num_persistent_param_in_dit=None, vram_limit=None, vram_buffer=0.5):
        self.vram_management_enabled = True
        if num_persistent_param_in_dit is not None:
            vram_limit = None
        else:
            if vram_limit is None:
                vram_limit = self.get_vram()
            vram_limit = vram_limit - vram_buffer
        if self.text_encoder is not None and not self.text_encoder_config:
            # NOTE: the vram_management of qwen encoder is not implemented
            dtype = next(iter(self.text_encoder.parameters())).dtype
            enable_vram_management(
                self.text_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Embedding: AutoWrappedModule,
                    T5RelativeEmbedding: AutoWrappedModule,
                    T5LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit is not None:
            dtype = next(iter(self.dit.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    FusedRMSNorm: AutoWrappedModule,
                    GatedDeltaNet: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.Conv1d: AutoWrappedModule,
                    torch.nn.Embedding: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit2 is not None:
            dtype = next(iter(self.dit2.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit2,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.vae is not None:
            dtype = next(iter(self.vae.parameters())).dtype
            enable_vram_management(
                self.vae,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    RMS_norm: AutoWrappedModule,
                    CausalConv3d: AutoWrappedModule,
                    Upsample: AutoWrappedModule,
                    torch.nn.SiLU: AutoWrappedModule,
                    torch.nn.Dropout: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=self.device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
        if self.image_encoder is not None:
            dtype = next(iter(self.image_encoder.parameters())).dtype
            enable_vram_management(
                self.image_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.motion_controller is not None:
            dtype = next(iter(self.motion_controller.parameters())).dtype
            enable_vram_management(
                self.motion_controller,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.vace is not None:
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.vace,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                    RMSNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.audio_encoder is not None:
            # TODO: need check
            dtype = next(iter(self.audio_encoder.parameters())).dtype
            enable_vram_management(
                self.audio_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.LayerNorm: AutoWrappedModule,
                    torch.nn.Conv1d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )

    def initialize_usp(self):
        import torch.distributed as dist
        from xfuser.core.distributed import initialize_model_parallel, init_distributed_environment
        dist.init_process_group(backend="nccl", init_method="env://")
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=1,
            ulysses_degree=dist.get_world_size(),
        )
        torch.cuda.set_device(dist.get_rank())

    def enable_usp(self):
        from xfuser.core.distributed import get_sequence_parallel_world_size
        raise NotImplementedError('sequence parallelism (USP) is not part of this release')

        for block in self.dit.blocks:
            block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
        self.dit.forward = types.MethodType(usp_dit_forward, self.dit)
        if self.dit2 is not None:
            for block in self.dit2.blocks:
                block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
            self.dit2.forward = types.MethodType(usp_dit_forward, self.dit2)
        self.sp_size = get_sequence_parallel_world_size()
        self.use_unified_sequence_parallel = True

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cuda",
        model_configs: list[ModelConfig] = [],
        dit = None,
        ref_dit=None,
        tokenizer_config: ModelConfig = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/*"),
        audio_processor_config: ModelConfig = None,
        redirect_common_files: bool = True,
        use_usp=False,
        text_encoder_config=dict(),
        offload_text_encoder=False,
        use_offloaded_feature=False,
        with_action_head=False,
        fake_vae_cfg_at_offloaded = dict(),
        **kwargs,
    ):

        # Initialize pipeline
        print('WanVideoPipelineACE: {}'.format(WanVideoPipelineACE))
        pipe = WanVideoPipelineACE(device=device, torch_dtype=torch_dtype, text_encoder_config=text_encoder_config)
        pipe.wam_ar_cfg = normalize_wam_ar_cfg(kwargs.get('wam_ar_cfg', None))
        pipe.wam_training_scheme = normalize_wam_training_scheme(kwargs.get('wam_training_scheme', None))
        pipe.simple_wam_cfg = normalize_simple_wam_cfg(kwargs.get('simple_wam_cfg', None))
        pipe.co_denoise_cfg = normalize_co_denoise_cfg(kwargs.get('co_denoise_cfg', None))
        pipe.uas_input_mask_cfg = normalize_uas_input_mask_cfg(kwargs.get('uas_input_mask_cfg', None))
        if (pipe.simple_wam_cfg['enabled'] or pipe.co_denoise_cfg['enabled']
                or pipe.uas_input_mask_cfg['enabled']):
            print(f'WanVideoPipelineACE simple_wam_cfg: {pipe.simple_wam_cfg} '
                  f'co_denoise_cfg: {pipe.co_denoise_cfg} '
                  f'uas_input_mask_cfg: {pipe.uas_input_mask_cfg}')
        multi_view_fm_loss_cfg = dict(enabled=False, reduction='global')
        multi_view_fm_loss_cfg.update(kwargs.get('multi_view_fm_loss_cfg') or {})
        if str(multi_view_fm_loss_cfg.get('reduction', 'global')) not in {'global', 'per_view_mean'}:
            raise ValueError(
                "multi_view_fm_loss_cfg.reduction must be 'global' or 'per_view_mean'"
            )
        pipe.multi_view_fm_loss_cfg = multi_view_fm_loss_cfg
        if pipe.wam_ar_cfg.get("enabled", False):
            print(f'WanVideoPipelineACE WAM-AR enabled: {pipe.wam_ar_cfg}')
        if pipe.wam_training_scheme.get("_explicit", False) or pipe.wam_training_scheme.get("mode") != "joint_diffusion":
            print(f'WanVideoPipelineACE WAM training scheme: {pipe.wam_training_scheme}')
        if use_usp: pipe.initialize_usp()

        pipe.with_action_head = with_action_head

        if 'loss_video_alpha' in kwargs:
            pipe.loss_video_alpha = kwargs['loss_video_alpha']
        else:
            pipe.loss_video_alpha = 1.0
        if 'loss_action_alpha' in kwargs:
            pipe.loss_action_alpha = kwargs['loss_action_alpha']
        else:
            pipe.loss_action_alpha = 1.0
        pipe.action_timestep_id_follow_video = kwargs.get('action_timestep_id_follow_video', False)
        pipe.action_step_weight_start = kwargs.get('action_step_weight_start', 1.0)
        pipe.action_step_weight_end = kwargs.get('action_step_weight_end', 1.0)

        # Download and load models
        model_manager = ModelManager()
        for model_config in model_configs:
            model_config.download_if_necessary(use_usp=use_usp)
            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or device,
                torch_dtype=model_config.offload_dtype or torch_dtype
            )

        if not use_offloaded_feature:
            assert len(text_encoder_config) > 0, "text_encoder_config is empty"
            # Load models
            text_encoder_type = text_encoder_config.pop('type')
            if text_encoder_type == 'Qwen3_5_TextEncoder':
                from ..models.wan_video_text_encoder_qwen3_5 import Qwen3_5_TextEncoder
                text_encoder = Qwen3_5_TextEncoder(dtype=torch_dtype, device=device, **text_encoder_config)
            elif text_encoder_type == 'QwenVLTextEncoder':
                from ..models.wan_video_text_encoder_qwenvl import QwenVLTextEncoder
                text_encoder = QwenVLTextEncoder(dtype=torch_dtype, device=device, **text_encoder_config)
            else:
                raise NotImplementedError("Not implemented for non-qwen text encoder")
        else:
            text_encoder = None
        pipe.use_offloaded_feature = use_offloaded_feature

        if isinstance(dit, list):
            pipe.dit, pipe.dit2 = dit
        else:
            pipe.dit = dit

        if ref_dit is not None:
            pipe.ref_dit = ref_dit
            pipe.use_dpo = True
        else:
            pipe.ref_dit = None
            pipe.use_dpo = False

        pipe.audio_encoder = None

        if use_offloaded_feature:
            # make fake vae
            from mmengine import Config as MMConfig
            fake_vae = MMConfig(fake_vae_cfg_at_offloaded)
            pipe.vae = fake_vae
        else:
            if (hasattr(pipe.dit, 'video_dit') and hasattr(pipe.dit.video_dit, 'double_patch_embeding') and pipe.dit.video_dit.double_patch_embeding) or \
                                                    (hasattr(pipe.dit, 'double_patch_embeding') and pipe.dit.double_patch_embeding):
                [vae, vae2], vae_paths = model_manager.fetch_model("wan_video_vae",require_model_path=True, index=2)
                pipe.vae =vae
                pipe.vae2 =vae2
                print(f'pipe.vae path: {vae_paths[0]}')
                print(f'pipe.vae2 path: {vae_paths[1]}')

                pipe.train_only_two_vae_match_loss = kwargs.get('train_only_two_vae_match_loss',True)

            else:
                pipe.vae = model_manager.fetch_model("wan_video_vae")
                pipe.vae2 = None
                pipe.train_only_two_vae_match_loss = True

        # Size division factor
        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        pipe.prompter = text_encoder

        if audio_processor_config is not None:
            audio_processor_config.download_if_necessary(use_usp=use_usp)
            from transformers import Wav2Vec2Processor
            pipe.audio_processor = Wav2Vec2Processor.from_pretrained(audio_processor_config.path)
        # Unified Sequence Parallel
        if use_usp: pipe.enable_usp()

        pipe.offload_text_encoder = offload_text_encoder
        if offload_text_encoder:
            print('enable offload_text_encoder')
            pipe.enable_vram_management_for_prompter()
        pipe._validate_simple_wam_co_denoise()
        return pipe

    def _validate_simple_wam_co_denoise(self):
        """Fail at build time for setups the Simple-WAM / co-denoise switches do not cover."""
        sw = (getattr(self, 'simple_wam_cfg', None) or normalize_simple_wam_cfg())['enabled']
        co = (getattr(self, 'co_denoise_cfg', None) or normalize_co_denoise_cfg())['enabled']
        if not (sw or co) or getattr(self, 'dit', None) is None:
            return
        video_dit, action_dit = self.dit.video_dit, self.dit.action_dit
        scheme = normalize_wam_training_scheme(getattr(self, 'wam_training_scheme', None))
        video_reads_action = bool(video_dit.video_attend_action) or (
            scheme.get('_explicit', False) and scheme['visibility'].get('video_to_action', 'none') == 'all')
        if video_dit.attn_method != 'flex':
            raise ValueError("simple_wam_cfg / co_denoise_cfg require video_dit.attn_method='flex'")
        if sw and (video_reads_action or not video_dit.restrict_history_query_to_history):
            # one-step video KV is prefilled without actions and history must stay causal
            # (official FastWAMJoint + first_frame_causal)
            raise ValueError('simple_wam_cfg needs video_attend_action=False and '
                             'restrict_history_query_to_history=True')
        if co:
            if getattr(action_dit, 'ffn_mode', 'single') != 'dual':
                raise ValueError('co_denoise_cfg needs the dual-FFN action DiT (latent + real heads)')
            if video_reads_action:
                raise ValueError('co_denoise_cfg needs video_attend_action=False: video would read '
                                 'latent tokens and break the per-sample unpaired masking')
            if (getattr(self, 'wam_ar_cfg', None) or {}).get('enabled', False):
                raise ValueError('co_denoise_cfg is not supported together with wam_ar_cfg')
            if any(getattr(m, 'use_seq_parallel', False) for m in action_dit.modules()):
                raise ValueError('co_denoise_cfg is not supported with sequence-parallel action blocks')

    def _uas_input_mask_enabled(self, action_domain=None):
        """uas_input_mask_cfg, restricted to the real (UAS-256) action domain."""
        cfg = getattr(self, 'uas_input_mask_cfg', None) or normalize_uas_input_mask_cfg()
        if not cfg['enabled']:
            return False
        default = getattr(getattr(getattr(self, 'dit', None), 'action_dit', None),
                          'default_action_domain', 'real')
        return normalize_action_domain(action_domain, default) == 'real'

    @staticmethod
    def _apply_uas_input_mask(action_latents, robot_action_mask, where):
        """Zero `action_latents` on loss-masked UAS slots.

        Training and inference both go through this one function, so the model sees exactly
        the same input in both. The strict shape check refuses a per-frame mask ([B, T]),
        which would broadcast over the slot axis and silently zero whole frames instead.
        """
        if robot_action_mask is None:
            raise ValueError(
                f'uas_input_mask_cfg is enabled but {where} carries no robot_action_mask, so the '
                'inactive UAS-256 slots cannot be identified; pass the same per-slot mask '
                'training used')
        mask = torch.as_tensor(robot_action_mask)
        if tuple(mask.shape) != tuple(action_latents.shape):
            raise ValueError(
                f'uas_input_mask_cfg needs a per-slot robot_action_mask shaped like the action '
                f'latents {tuple(action_latents.shape)}, but {where} has {tuple(mask.shape)}')
        return action_latents * mask.to(device=action_latents.device, dtype=action_latents.dtype)

    def load_models_to_device(self, model_names=[]):
        if self.offload_text_encoder:
            for name, model in self.named_children():
                if name not in model_names:
                    if hasattr(model, "vram_management_enabled") and model.vram_management_enabled:
                        # print('offload {}'.format(name))
                        for s_name, module in model.named_modules():
                            # print('offload {} {}'.format(name, s_name))
                            if hasattr(module, "offload"):
                                module.offload()

                                # try:
                                #     module.offload()
                                # except Exception:
                                #     pass
                    else:
                        pass

            torch.cuda.empty_cache()

            # Bring requested models to device (onload wrappers when available)
            for name, model in self.named_children():
                if name in model_names:
                    if hasattr(model, "vram_management_enabled") and model.vram_management_enabled:
                        # print('onload {}'.format(name))
                        for s_name, module in model.named_modules():
                            # print('onload {} {}'.format(name, s_name))
                            if hasattr(module, "onload"):
                                module.onload()
                                # try:
                                #     module.onload()
                                # except Exception:
                                #     pass
                    else:
                        model.to(self.device)

    def _resolve_solver_method(self, solver_method):
        if solver_method is None:
            solver_method = os.environ.get("KAIROS_SOLVER_METHOD", "euler")
        solver_method = str(solver_method).strip().lower()
        return solver_method or "euler"

    def _get_scheduler_sigmas(self, base_scheduler):
        if not hasattr(base_scheduler, "sigmas") or base_scheduler.sigmas is None:
            return None
        try:
            return [float(v) for v in base_scheduler.sigmas.detach().cpu().flatten().tolist()]
        except Exception:
            return None

    def _build_unipc_scheduler(self, base_scheduler, num_inference_steps, sigma_shift):
        from ..schedulers.fm_solvers_unipc import FlowUniPCMultistepScheduler

        unipc_order = int(os.environ.get("KAIROS_UNIPC_SOLVER_ORDER", "2"))
        unipc_solver_type = os.environ.get("KAIROS_UNIPC_SOLVER_TYPE", "bh2").strip().lower()
        unipc_predict_x0 = int(os.environ.get("KAIROS_UNIPC_PREDICT_X0", "1")) >= 1
        unipc_lower_order_final = int(os.environ.get("KAIROS_UNIPC_LOWER_ORDER_FINAL", "1")) >= 1

        disable_corrector_env = os.environ.get("KAIROS_UNIPC_DISABLE_CORRECTOR", "").strip()
        disable_corrector = []
        if disable_corrector_env:
            try:
                disable_corrector = [
                    int(x) for x in disable_corrector_env.split(",") if x.strip() != ""
                ]
            except Exception:
                disable_corrector = []

        unipc_scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=int(getattr(base_scheduler, "num_train_timesteps", 1000)),
            solver_order=unipc_order,
            prediction_type="flow_prediction",
            shift=float(sigma_shift),
            use_dynamic_shifting=False,
            predict_x0=unipc_predict_x0,
            solver_type=unipc_solver_type,
            lower_order_final=unipc_lower_order_final,
            disable_corrector=disable_corrector,
            final_sigmas_type="zero",
        )

        sigmas_list = self._get_scheduler_sigmas(base_scheduler)
        # FlowMatchScheduler has already applied WAM-specific shifting. Reuse
        # its sigmas directly and avoid applying sigma_shift a second time.
        shift_for_unipc = 1.0 if sigmas_list is not None else None
        unipc_scheduler.set_timesteps(
            num_inference_steps=int(num_inference_steps),
            device=self.device,
            sigmas=sigmas_list,
            shift=shift_for_unipc,
        )
        try:
            unipc_scheduler.set_begin_index(0)
        except Exception:
            pass
        return unipc_scheduler

    def _build_dpmpp_scheduler(self, base_scheduler, num_inference_steps, sigma_shift):
        from ..schedulers.fm_solvers_dpmpp import (
            FlowDPMSolverMultistepScheduler,
            get_sampling_sigmas,
            retrieve_timesteps,
        )

        dpmpp_order = int(os.environ.get("KAIROS_DPMPP_SOLVER_ORDER", "2"))
        dpmpp_solver_type = os.environ.get("KAIROS_DPMPP_SOLVER_TYPE", "midpoint").strip().lower()
        dpmpp_lower_order_final = int(os.environ.get("KAIROS_DPMPP_LOWER_ORDER_FINAL", "1")) >= 1
        dpmpp_euler_at_final = int(os.environ.get("KAIROS_DPMPP_EULER_AT_FINAL", "0")) >= 1

        dpmpp_scheduler = FlowDPMSolverMultistepScheduler(
            num_train_timesteps=int(getattr(base_scheduler, "num_train_timesteps", 1000)),
            solver_order=dpmpp_order,
            prediction_type="flow_prediction",
            algorithm_type="dpmsolver++",
            solver_type=dpmpp_solver_type,
            shift=1.0,
            use_dynamic_shifting=False,
            lower_order_final=dpmpp_lower_order_final,
            euler_at_final=dpmpp_euler_at_final,
            final_sigmas_type="zero",
        )

        sigmas_list = self._get_scheduler_sigmas(base_scheduler)
        if sigmas_list is None:
            sigmas_list = get_sampling_sigmas(int(num_inference_steps), float(sigma_shift))
        else:
            sigmas_list = np.asarray(sigmas_list, dtype=np.float32)
        retrieve_timesteps(dpmpp_scheduler, device=self.device, sigmas=sigmas_list, shift=1.0)
        try:
            dpmpp_scheduler.set_begin_index(0)
        except Exception:
            pass
        return dpmpp_scheduler

    def _solver_step(self, base_scheduler, solver_scheduler, model_output, progress_id, sample):
        if solver_scheduler is None:
            return base_scheduler.step(model_output, base_scheduler.timesteps[progress_id], sample)

        sample_fp32 = sample.to(dtype=torch.float32)
        model_output_fp32 = model_output.to(dtype=torch.float32)
        prev_sample = solver_scheduler.step(
            model_output_fp32,
            solver_scheduler.timesteps[progress_id],
            sample_fp32,
        ).prev_sample
        return prev_sample.to(dtype=sample.dtype)

    def _inference_rope_kwargs(self, inputs_shared, *, with_action=False):
        """Use the same physical clock for joint and cached inference paths."""
        fps = inputs_shared.get("fps")  # Rate of decoded frames handed to the VAE.
        action_fps = inputs_shared.get("action_fps")
        base_fps = float(inputs_shared.get("fps_rope_base_fps", 16.0))
        mode = inputs_shared.get("action_rope_mode", "physical")
        offset = inputs_shared.get("action_start_frame_offset", 1.0)
        if not np.isfinite(base_fps) or base_fps <= 0:
            raise ValueError("fps_rope_base_fps must be finite and positive")
        if mode not in ("physical", "legacy"):
            raise ValueError(f"Unknown action RoPE mode: {mode!r}")
        batch_size = inputs_shared.get("batch_size")
        if batch_size is None and "latents" in inputs_shared:
            batch_size = inputs_shared["latents"].shape[0]
        values = [("fps", fps, True)]
        if with_action:
            values.extend((("action_fps", action_fps, True),
                           ("action_start_frame_offset", offset, False)))
        for name, raw, positive in values:
            if raw is None:
                continue
            value = torch.as_tensor(raw)
            if value.ndim > 1 or value.numel() == 0 or (
                batch_size is not None and value.numel() not in (1, batch_size)
            ):
                raise ValueError(f"{name} must be a scalar or [B] with B={batch_size}")
            if not bool(torch.isfinite(value).all()) or (
                positive and not bool((value > 0).all())
            ):
                requirement = "finite and positive" if positive else "finite"
                raise ValueError(f"{name} must be {requirement}")
        video_kwargs = dict(fps=fps, base_fps=base_fps)
        if not with_action:
            return video_kwargs, {}
        physical = mode == "physical" and (fps is not None or action_fps is not None)
        if physical:
            if fps is None or action_fps is None:
                raise ValueError("physical action inference requires both video FPS and action FPS")
            if self.dit.video_dit.patch_size[0] != 1:
                raise ValueError("physical action inference requires temporal patch size 1")
            if self.time_division_factor != 4:
                raise ValueError("physical action inference requires VAE temporal compression 4")
        return video_kwargs, dict(
            fps=action_fps,
            base_fps=30.0,
            rope_mode="physical" if physical else "legacy",
            video_freqs=self.dit.video_dit.freqs,
            physical_base_fps=base_fps,
            temporal_compression_factor=4.0,
            start_frame_offset=offset,
            action_domain=inputs_shared.get('action_domain'),
        )

    @torch.no_grad()
    def infer_video_action_joint(
        self, 
        inputs_shared,
        inputs_posi,
        inputs_nega,
        switch_DiT_boundary,
        progress_bar_cmd,
        cfg_scale,
        cfg_merge,
        tiled,
        tile_size,
        tile_stride,
        solver_video=None,
        solver_action=None,
    ):

        video_rope, action_rope = self._inference_rope_kwargs(inputs_shared, with_action=True)
        assert len(inputs_shared["latents"].shape) == 5
        # [B, C, T, H, W]
        b,c,t,h,w = inputs_shared["latents"].shape
        video_seq_len = t * h * w // self.dit.video_dit.patch_size[1] // self.dit.video_dit.patch_size[2]
        video_tokens_per_frame = h * w // self.dit.video_dit.patch_size[1] // self.dit.video_dit.patch_size[2]
        if "first_frame_latents" in inputs_shared:
            num_history_frames = inputs_shared["first_frame_latents"].shape[2]
        else:
            num_history_frames = 0
        
        action_seq_len = inputs_shared["noise_action"].shape[1]

        attention_mask_d = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            num_history_frames=num_history_frames,
            device=inputs_shared["latents"].device,
            mask_types=['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
            all_atten_history = self.dit.video_dit.all_atten_history,
            atten_modes = self.dit.video_dit.atten_modes,
            window_size=self.dit.video_dit.window_size,
            dilated_length=self.dit.video_dit.dilated_length,
            flex_block_size=self.dit.video_dit.flex_block_size,
            attn_method=self.dit.video_dit.attn_method,
            restrict_history_query_to_history=self.dit.video_dit.restrict_history_query_to_history,
            action_attend_all_video=self.dit.video_dit.action_attend_all_video,
            video_attend_action=self.dit.video_dit.video_attend_action,
            # Simple-WAM trains action on every video token (official FastWAMJoint mask).
            action_attend_video_mode=("all_history_causal"
                                      if (getattr(self, 'simple_wam_cfg', None) or normalize_simple_wam_cfg())['enabled']
                                      else self.dit.video_dit.action_attend_video_mode),
        )

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}

        assert len(self.scheduler.timesteps) == len(self.scheduler_action.timesteps)

        # uas_input_mask_cfg: same contract as infer_action -- inactive UAS-256 slots are
        # 0 in the model input at the start and after every solver step.
        uas_input_mask_on = self._uas_input_mask_enabled(inputs_shared.get('action_domain'))
        if uas_input_mask_on:
            inputs_shared["noise_action"] = self._apply_uas_input_mask(
                inputs_shared["noise_action"], inputs_shared.get('robot_action_mask'),
                'this joint inference call')

        for progress_id, (timestep, timestep_action) in enumerate(progress_bar_cmd(zip(self.scheduler.timesteps, self.scheduler_action.timesteps), total=len(self.scheduler.timesteps))):
            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            timestep_action = timestep_action.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            # Inference

            noise_pred_posi, noise_pred_action_posi = mot_infer_joint_video_action_dit_once(
                video_dit=self.dit.video_dit,
                action_dit=self.dit.action_dit,
                
                context=inputs_posi["context"],
                context_mask=inputs_posi["context_mask"],
                attention_mask_d=attention_mask_d,

                latents=inputs_shared["latents"],
                timestep=timestep,
                fuse_vae_embedding_in_latents=inputs_shared.get("fuse_vae_embedding_in_latents", False),
                first_frame_latents=inputs_shared.get("first_frame_latents", None),
                action_latents=inputs_shared["noise_action"],
                timestep_action=timestep_action,
                **video_rope,
                action_fps=action_rope["fps"],
                action_base_fps=action_rope["base_fps"],
                action_rope_mode=action_rope["rope_mode"],
                video_temporal_compression_factor=action_rope["temporal_compression_factor"],
                action_start_frame_offset=action_rope["start_frame_offset"],
                action_domain=action_rope['action_domain'],
            )
        

            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega =mot_infer_pure_video_dit_once(
                        video_dit=self.dit.video_dit,
                        latents=inputs_shared["latents"],
                        first_frame_latents=inputs_shared.get("first_frame_latents", None),
                        fuse_vae_embedding_in_latents=inputs_shared.get("fuse_vae_embedding_in_latents", False),
                        timestep = timestep,
                        context=inputs_nega["context"],
                        context_mask=inputs_nega["context_mask"],
                        attention_mask_d=attention_mask_d,
                        **video_rope,
                    )
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi

            noise_pred_action = noise_pred_action_posi

            # Scheduler
            inputs_shared["latents"] = self._solver_step(
                self.scheduler,
                solver_video,
                noise_pred,
                progress_id,
                inputs_shared["latents"],
            )
            if "first_frame_latents" in inputs_shared:
                his_t = inputs_shared["first_frame_latents"].shape[2]
                inputs_shared["latents"][:, :, 0:his_t] = inputs_shared["first_frame_latents"]
            


            inputs_shared["noise_action"] = self._solver_step(
                self.scheduler_action,
                solver_action,
                noise_pred_action,
                progress_id,
                inputs_shared["noise_action"],
            )
            if uas_input_mask_on:
                # keep the inactive slots at exactly 0 for the next step / the output
                inputs_shared["noise_action"] = self._apply_uas_input_mask(
                    inputs_shared["noise_action"], inputs_shared.get('robot_action_mask'),
                    'this joint inference call')
        # Decode
        self.load_models_to_device(['vae'])
        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video = self.vae_output_to_video(video)

        action = inputs_shared["noise_action"].detach()

        return {
            "video": video,
            "action": action,
        }


    @torch.no_grad()
    def infer_video_with_action_cache(
        self,
        inputs_shared,
        inputs_posi,
        inputs_nega,
        switch_DiT_boundary,
        progress_bar_cmd,
        cfg_scale,
        cfg_merge,
        tiled,
        tile_size,
        tile_stride,
        solver_video=None,
    ):
        video_rope, action_rope = self._inference_rope_kwargs(inputs_shared, with_action=True)
        if self.dit.video_dit.attn_method != "flex":
            raise ValueError("video_action_condition inference requires video_dit.attn_method='flex'.")
        if cfg_merge:
            raise NotImplementedError("video_action_condition inference does not support cfg_merge=True yet.")
        if "robot_action" not in inputs_shared:
            raise ValueError("video_action_condition inference requires robot_action.")

        b, c, t, h, w = inputs_shared["latents"].shape
        video_seq_len = t * h * w // self.dit.video_dit.patch_size[1] // self.dit.video_dit.patch_size[2]
        video_tokens_per_frame = h * w // self.dit.video_dit.patch_size[1] // self.dit.video_dit.patch_size[2]
        if "first_frame_latents" in inputs_shared:
            num_history_frames = inputs_shared["first_frame_latents"].shape[2]
        else:
            num_history_frames = 0

        wam_training_scheme = normalize_wam_training_scheme(getattr(self, "wam_training_scheme", None))
        action_condition_timestep = wam_training_scheme["streams"]["action"].get("condition_timestep", 0.0)
        action_latents = inputs_shared["robot_action"].to(dtype=self.torch_dtype, device=self.device)
        robot_action_mask = inputs_shared.get("robot_action_mask", None)
        if robot_action_mask is not None:
            action_latents = action_latents * robot_action_mask.to(device=self.device, dtype=action_latents.dtype)
        action_seq_len = action_latents.shape[1]
        timestep_action = torch.tensor([float(action_condition_timestep or 0.0)], dtype=self.torch_dtype, device=self.device)

        attention_mask_d = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            num_history_frames=num_history_frames,
            device=inputs_shared["latents"].device,
            mask_types=["video_with_action_cache", "action_only", "video_only"],
            all_atten_history=self.dit.video_dit.all_atten_history,
            atten_modes=self.dit.video_dit.atten_modes,
            window_size=self.dit.video_dit.window_size,
            dilated_length=self.dit.video_dit.dilated_length,
            flex_block_size=self.dit.video_dit.flex_block_size,
            attn_method=self.dit.video_dit.attn_method,
            restrict_history_query_to_history=self.dit.video_dit.restrict_history_query_to_history,
            action_attend_all_video=self.dit.video_dit.action_attend_all_video,
            video_attend_action=True,
            action_attend_video_mode="none",
        )

        self.load_models_to_device(self.in_iteration_models)
        action_kv_cache_posi = mot_infer_pure_action_dit_cache_once(
            action_dit=self.dit.action_dit,
            action_latents=action_latents,
            timestep_action=timestep_action,
            context=inputs_posi["context"],
            context_mask=inputs_posi["context_mask"],
            attention_mask_d=attention_mask_d,
            **action_rope,
        )
        action_kv_cache_nega = None
        if cfg_scale != 1.0 and not cfg_merge:
            action_kv_cache_nega = mot_infer_pure_action_dit_cache_once(
                action_dit=self.dit.action_dit,
                action_latents=action_latents,
                timestep_action=timestep_action,
                context=inputs_nega["context"],
                context_mask=inputs_nega["context_mask"],
                attention_mask_d=attention_mask_d,
                **action_rope,
            )

        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            noise_pred_posi = mot_infer_pure_video_dit_once_with_action_cache(
                video_dit=self.dit.video_dit,
                latents=inputs_shared["latents"],
                first_frame_latents=inputs_shared.get("first_frame_latents", None),
                fuse_vae_embedding_in_latents=inputs_shared.get("fuse_vae_embedding_in_latents", False),
                timestep=timestep,
                context=inputs_posi["context"],
                context_mask=inputs_posi["context_mask"],
                attention_mask_d=attention_mask_d,
                action_kv_cache=action_kv_cache_posi,
                **video_rope,
            )
            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega = mot_infer_pure_video_dit_once_with_action_cache(
                        video_dit=self.dit.video_dit,
                        latents=inputs_shared["latents"],
                        first_frame_latents=inputs_shared.get("first_frame_latents", None),
                        fuse_vae_embedding_in_latents=inputs_shared.get("fuse_vae_embedding_in_latents", False),
                        timestep=timestep,
                        context=inputs_nega["context"],
                        context_mask=inputs_nega["context_mask"],
                        attention_mask_d=attention_mask_d,
                        action_kv_cache=action_kv_cache_nega,
                        **video_rope,
                    )
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi

            inputs_shared["latents"] = self._solver_step(
                self.scheduler,
                solver_video,
                noise_pred,
                progress_id,
                inputs_shared["latents"],
            )
            if "first_frame_latents" in inputs_shared:
                his_t = inputs_shared["first_frame_latents"].shape[2]
                inputs_shared["latents"][:, :, 0:his_t] = inputs_shared["first_frame_latents"]

        self.load_models_to_device(['vae'])
        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])
        return {
            "video": video,
        }


    @torch.no_grad()
    def infer_video(
        self, 
        inputs_shared,
        inputs_posi,
        inputs_nega,
        switch_DiT_boundary,
        progress_bar_cmd,
        cfg_scale,
        cfg_merge,
        tiled,
        tile_size,
        tile_stride,
        solver_video=None,
    ):

        video_rope, _ = self._inference_rope_kwargs(inputs_shared)
        assert len(inputs_shared["latents"].shape) == 5
        # [B, C, T, H, W]
        b,c,t,h,w = inputs_shared["latents"].shape
        video_seq_len = t * h * w // self.dit.video_dit.patch_size[1] // self.dit.video_dit.patch_size[2]
        video_tokens_per_frame = h * w // self.dit.video_dit.patch_size[1] // self.dit.video_dit.patch_size[2]
        if "first_frame_latents" in inputs_shared:
            num_history_frames = inputs_shared["first_frame_latents"].shape[2]
        else:
            num_history_frames = 0

        attention_mask_d = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len,
            action_seq_len=0,
            video_tokens_per_frame=video_tokens_per_frame,
            num_history_frames=num_history_frames,
            device=inputs_shared["latents"].device,
            mask_types=['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
            all_atten_history = self.dit.video_dit.all_atten_history,
            atten_modes = self.dit.video_dit.atten_modes,
            window_size=self.dit.video_dit.window_size,
            dilated_length=self.dit.video_dit.dilated_length,
            flex_block_size=self.dit.video_dit.flex_block_size,
            attn_method=self.dit.video_dit.attn_method,
            restrict_history_query_to_history=self.dit.video_dit.restrict_history_query_to_history,
            action_attend_all_video=self.dit.video_dit.action_attend_all_video,
            video_attend_action=self.dit.video_dit.video_attend_action,
            action_attend_video_mode=self.dit.video_dit.action_attend_video_mode,
        )

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            # Switch DiT if necessary
            if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2

            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            # Inference
            noise_pred_posi = mot_infer_pure_video_dit_once(
                video_dit=self.dit.video_dit,
                latents=inputs_shared["latents"],
                first_frame_latents=inputs_shared.get("first_frame_latents", None),
                fuse_vae_embedding_in_latents=inputs_shared.get("fuse_vae_embedding_in_latents", False),
                timestep = timestep,
                context=inputs_posi["context"],
                context_mask=inputs_posi["context_mask"],
                attention_mask_d=attention_mask_d,
                **video_rope,
            )
            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega =mot_infer_pure_video_dit_once(
                        video_dit=self.dit.video_dit,
                        latents=inputs_shared["latents"],
                        first_frame_latents=inputs_shared.get("first_frame_latents", None),
                        fuse_vae_embedding_in_latents=inputs_shared.get("fuse_vae_embedding_in_latents", False),
                        timestep = timestep,
                        context=inputs_nega["context"],
                        context_mask=inputs_nega["context_mask"],
                        attention_mask_d=attention_mask_d,
                        **video_rope,
                    )

                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi

            # Scheduler
            inputs_shared["latents"] = self._solver_step(
                self.scheduler,
                solver_video,
                noise_pred,
                progress_id,
                inputs_shared["latents"],
            )

            if "first_frame_latents" in inputs_shared:
                his_t = inputs_shared["first_frame_latents"].shape[2]
                inputs_shared["latents"][:, :, 0:his_t] = inputs_shared["first_frame_latents"]

        # Decode
        self.load_models_to_device(['vae'])
        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])

        return {
            "video": video,
        }

    @torch.no_grad()
    def infer_action(
        self, 
        inputs_shared,
        inputs_posi,
        inputs_nega,
        switch_DiT_boundary,
        progress_bar_cmd,
        solver_action=None,
        solver_co=None,
    ):
        video_rope, action_rope = self._inference_rope_kwargs(inputs_shared, with_action=True)
        latents_action = inputs_shared['noise_action']
        # uas_input_mask_cfg: training never showed the model a non-zero inactive UAS slot,
        # so the masking has to hold at the start AND after every solver step (the model's
        # prediction on those slots is unconstrained and would re-introduce values).
        uas_input_mask_on = self._uas_input_mask_enabled(inputs_shared.get('action_domain'))
        if uas_input_mask_on:
            latents_action = self._apply_uas_input_mask(
                latents_action, inputs_shared.get('robot_action_mask'), 'this inference call')

        first_frame_latents = inputs_shared["first_frame_latents"]
        simple_wam = (getattr(self, 'simple_wam_cfg', None) or normalize_simple_wam_cfg())['enabled']
        co_cfg = getattr(self, 'co_denoise_cfg', None) or normalize_co_denoise_cfg()
        latents_co = inputs_shared.get('noise_co_latent')
        if simple_wam:
            # One-step future video (Simple-WAM): history clean, future kept at Gaussian
            # noise and encoded once at the fully-noised endpoint; its KV serves every
            # action denoising step.
            prefill_timestep = self.scheduler.timesteps.max().reshape(1).to(dtype=self.torch_dtype, device=self.device)
        else:
            prefill_timestep = None

        # *****************************************************
        # infer video-dit once || start

        # pre video dit
        video_pre = mot_pre_video_dit(dit=self.dit.video_dit,
                        first_frame_latents=first_frame_latents,
                        latents=inputs_shared["latents"], 
                        context=inputs_posi["context"], 
                        context_mask=inputs_posi["context_mask"],
                        fuse_vae_embedding_in_latents=inputs_shared["fuse_vae_embedding_in_latents"],
                        timestep=prefill_timestep,
                        **video_rope,
                        )

        video_seq_len = int(video_pre["x"].shape[1])
        history_tokens = first_frame_latents.shape[2] * video_pre["tokens_per_frame"]
        if simple_wam:
            if video_seq_len <= history_tokens:
                raise ValueError('simple-wam inference needs future video frames: pass num_frames equal to '
                                 'the training clip length (VAE input frames), not 1')
        else:
            # in action infer mode, no need predict video, all video tokens are input_image's latents
            assert video_seq_len == history_tokens
        co_kwargs = {}
        action_seq_len = latents_action.shape[1]
        if latents_co is not None:
            co_kwargs = dict(action_real_len=action_seq_len, co_visibility=co_cfg['visibility'],
                             co_valid=inputs_shared.get('co_valid'))
            action_seq_len += latents_co.shape[1]

        attention_mask_d = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=int(video_pre["tokens_per_frame"]),
            num_history_frames=first_frame_latents.shape[2],
            device=video_pre["x"].device,
            mask_types=['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
            all_atten_history = self.dit.video_dit.all_atten_history,
            atten_modes = self.dit.video_dit.atten_modes,
            window_size=self.dit.video_dit.window_size,
            dilated_length=self.dit.video_dit.dilated_length,
            flex_block_size=self.dit.video_dit.flex_block_size,
            attn_method=self.dit.video_dit.attn_method,
            restrict_history_query_to_history=self.dit.video_dit.restrict_history_query_to_history,
            action_attend_all_video=self.dit.video_dit.action_attend_all_video,
            video_attend_action=self.dit.video_dit.video_attend_action,
            action_attend_video_mode="all_history_causal" if simple_wam else self.dit.video_dit.action_attend_video_mode,
            **co_kwargs,
        )

        mot_kv_cache_out = mot_dit_blocks_forward(
            dit_d={
                "video": self.dit.video_dit,
            },
            attention_mask_d=attention_mask_d,
            embed_d={
                "video": video_pre['x'],
            },
            freqs_d={
                "video": video_pre['freqs'],
            },
            context_d={
                "video": {
                    "context": video_pre['context'],
                    "context_mask": video_pre['context_mask'],
                },
            },
            t_mod_d={
                "video": video_pre['t_mod'],
            },
            video_seq_len=video_seq_len,
            return_kv_cache=True,
        )
        video_kv_cache = mot_kv_cache_out['kv_cache']['video']

        # infer video-dit once || end
        # *****************************************************

        # action Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}

        for progress_id, timestep_action in enumerate(progress_bar_cmd(self.scheduler_action.timesteps)):
            # Switch DiT if necessary
            if timestep_action.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2
            # Timestep
            timestep_action = timestep_action.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            
            pred_action_posi = mot_infer_pure_action_dit_once_with_video_cache(
                action_dit=self.dit.action_dit,
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=inputs_posi['context'],
                context_mask=inputs_posi['context_mask'],
                attention_mask_d=attention_mask_d,
                video_kv_cache=video_kv_cache,
                video_seq_len=video_seq_len,
                co_latent_tokens=latents_co,
                co_latent_fps=inputs_shared.get('co_latent_fps'),
                **action_rope,
            )
            pred_action = pred_action_posi
            if latents_co is not None:
                pred_action, pred_co = pred_action
                latents_co = self._solver_step(
                    self.scheduler_action, solver_co, pred_co, progress_id, latents_co)
            latents_action = self._solver_step(
                self.scheduler_action,
                solver_action,
                pred_action,
                progress_id,
                latents_action,
            )
            if uas_input_mask_on:
                # keep the inactive slots at exactly 0 for the next step / the output
                latents_action = self._apply_uas_input_mask(
                    latents_action, inputs_shared.get('robot_action_mask'), 'this inference call')

        # TODO: action denormilze
        out = {
            "action": latents_action.detach(),
        }
        if latents_co is not None:
            out["co_latent"] = latents_co.detach()
        return out

    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        # First-last-frame-to-video
        end_image: Optional[Image.Image] = None,

        # wam
        robot_state: Optional[torch.Tensor] = None,
        robot_state_mask = None,
        robot_action: Optional[torch.Tensor] = None,
        robot_action_mask: Optional[torch.Tensor] = None,
        robot_action_horizon: Optional[int] = 17,
        wam_infer_mode: Optional[str] = "video",
        drop_visual_token_in_vlm_probs: Optional[bool] = False,

        # Video-to-video
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # Speech-to-video
        input_audio: Optional[np.array] = None,
        audio_embeds: Optional[torch.Tensor] = None,
        audio_sample_rate: Optional[int] = 16000,
        s2v_pose_video: Optional[list[Image.Image]] = None,
        s2v_pose_latents: Optional[torch.Tensor] = None,
        motion_video: Optional[list[Image.Image]] = None,
        # ControlNet
        control_video: Optional[list[Image.Image]] = None,
        reference_image: Optional[Image.Image] = None,
        # Camera control
        camera_control_direction: Optional[Literal["Left", "Right", "Up", "Down", "LeftUp", "LeftDown", "RightUp", "RightDown"]] = None,
        camera_control_speed: Optional[float] = 1/54,
        camera_control_origin: Optional[tuple] = (0, 0.532139961, 0.946026558, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
        # VACE
        vace_video: Optional[list[Image.Image]] = None,
        vace_video_mask: Optional[Image.Image] = None,
        vace_reference_image: Optional[Image.Image] = None,
        vace_scale: Optional[float] = 1.0,
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        # Boundary
        switch_DiT_boundary: Optional[float] = 0.875,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Speed control
        motion_bucket_id: Optional[int] = None,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # Sliding window
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # progress_bar
        progress_bar_cmd=tqdm,
        solver_method: Optional[str] = None,
        # FPS-RoPE: omit both rates to retain the legacy inference interface.
        fps=None,
        action_fps=None,
        fps_rope_base_fps: float = 16.0,
        action_rope_mode: str = "physical",
        action_start_frame_offset: float = 1.0,
        action_domain: Optional[str] = None,
        # co-denoise inference: latent horizon / FPS (default from co_denoise_cfg) and an
        # optional per-sample [B] flag; samples flagged False run as unpaired (UAS-only) samples
        co_latent_horizon: Optional[int] = None,
        co_latent_fps=None,
        co_latent_valid=None,
    ):
        ar_mode_map = {
            "action_ar": "action",
            "video_ar": "video",
            "video_action_joint_ar": "video_action_joint",
            "action_condition": "video_action_condition",
            "video_action_condition_ar": "video_action_condition",
        }
        wam_infer_mode = ar_mode_map.get(wam_infer_mode, wam_infer_mode)
        batch_size = len(prompt) if isinstance(prompt, (list, tuple)) else 1
        rope_inputs = dict(
            fps=fps,
            action_fps=action_fps,
            fps_rope_base_fps=fps_rope_base_fps,
            action_rope_mode=action_rope_mode,
            action_start_frame_offset=action_start_frame_offset,
            batch_size=batch_size,
        )
        # Validate before scheduler setup, model loading, and video/VLM encoding.
        self._inference_rope_kwargs(
            rope_inputs,
            with_action=wam_infer_mode in ("action", "video_action_joint", "video_action_condition"),
        )
        env_steps = os.environ.get("KAIROS_NUM_INFERENCE_STEPS", "").strip()
        if env_steps:
            try:
                num_inference_steps = int(float(env_steps))
            except Exception:
                pass

        # Scheduler
        # 1) latent temporal size
        latent_T = (num_frames - 1) // self.time_division_factor + 1
        if vace_reference_image is not None:
            latent_T += 1

        # 2) latent spatial size (depends on the VAE downsampling)
        u = getattr(self.vae, "upsampling_factor", 8)
        latent_H = height // u
        latent_W = width  // u

        # 3) patch size (from the DiT if available, else 4)
        ps = getattr(self.dit.video_dit, "patch_size", 4)
        if isinstance(ps, (tuple, list)):
            ph, pw = ps[-2], ps[-1]
        else:
            ph = pw = ps

        dynamic_shift_len = ((latent_H + ph - 1) // ph) * ((latent_W + pw - 1) // pw)

        # 4) pass dynamic_shift_len
        self.scheduler.set_timesteps(
            num_inference_steps,
            denoising_strength=denoising_strength,
            training=False,
            shift=sigma_shift,
            dynamic_shift_len=dynamic_shift_len,
            num_frames=latent_T
        )

        self.scheduler_action.set_timesteps(
            num_inference_steps,
            denoising_strength=denoising_strength,
            training=False,
            shift=sigma_shift,
        )

        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
            "positive": True,
            "drop_visual_token_in_vlm_probs": drop_visual_token_in_vlm_probs,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
            "positive": False,
            "drop_visual_token_in_vlm_probs": drop_visual_token_in_vlm_probs,
        }
        inputs_shared = {
            "input_image": input_image,
            "end_image": end_image,
            "input_video": input_video, "denoising_strength": denoising_strength,
            "control_video": control_video, "reference_image": reference_image,
            "camera_control_direction": camera_control_direction, "camera_control_speed": camera_control_speed, "camera_control_origin": camera_control_origin,
            "vace_video": vace_video, "vace_video_mask": vace_video_mask, "vace_reference_image": vace_reference_image, "vace_scale": vace_scale,
            "seed": seed, "rand_device": rand_device,
            **rope_inputs,
            "action_domain": action_domain,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "motion_bucket_id": motion_bucket_id,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size, "sliding_window_stride": sliding_window_stride,
            "input_audio": input_audio, "audio_sample_rate": audio_sample_rate, "s2v_pose_video": s2v_pose_video, "audio_embeds": audio_embeds, "s2v_pose_latents": s2v_pose_latents, "motion_video": motion_video,

        }

        if robot_state is not None:
            inputs_shared["robot_state"] = robot_state
            inputs_shared["robot_state_mask"] = robot_state_mask
        if robot_action is None and robot_action_mask is not None:
            # Action-mode inference passes only robot_action_horizon (no GT action), but
            # uas_input_mask_cfg still needs the per-slot mask, so keep it either way.
            inputs_shared["robot_action_mask"] = robot_action_mask
        if robot_action is not None:
            inputs_shared["robot_action"] = robot_action
            inputs_shared["robot_action_mask"] = robot_action_mask
            inputs_shared["robot_action_horizon"] = robot_action.shape[1]
        elif robot_action_horizon is not None:
            # Action-mode inference with an explicit horizon and no GT action
            # (e.g. latent-domain eval): still seed noise_action with the
            # caller-supplied horizon, otherwise WanVideoUnit_NoiseInitializer
            # skips it and infer_action raises KeyError.
            inputs_shared["robot_action_horizon"] = robot_action_horizon

        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        inputs_shared["latents"].to(self.device)

        co_cfg = getattr(self, 'co_denoise_cfg', None) or normalize_co_denoise_cfg()
        use_co = False
        if wam_infer_mode == "action" and co_cfg['enabled']:
            dual = getattr(self.dit.action_dit, 'ffn_mode', 'single') == 'dual'
            domain = normalize_action_domain(action_domain, self.dit.action_dit.default_action_domain) if dual else 'real'
            use_co = dual and domain == 'real'
        horizon = co_latent_horizon if co_latent_horizon is not None else co_cfg['infer_latent_horizon']
        if use_co and horizon is None:
            raise ValueError('co-denoise inference needs co_latent_horizon (or co_denoise_cfg.infer_latent_horizon)')
        # co_latent_horizon=0: plain UAS inference, as for unpaired training samples.
        use_co = use_co and int(horizon) > 0
        co_valid = None
        if use_co and co_latent_valid is not None:
            co_valid = tuple(bool(v) for v in torch.as_tensor(co_latent_valid).reshape(-1).tolist())
            if len(co_valid) != batch_size:
                raise ValueError(f'co_latent_valid has {len(co_valid)} entries for batch {batch_size}')
            use_co = any(co_valid)
            co_valid = None if all(co_valid) else co_valid
        if use_co:
            inputs_shared["co_valid"] = co_valid
            # seeds may be per sample (list) where generate_noise supports it (G1 eval batches)
            co_seed = (None if seed is None else
                       [int(v) + 1 for v in seed] if isinstance(seed, (list, tuple)) else int(seed) + 1)
            inputs_shared["noise_co_latent"] = self.generate_noise(
                [batch_size, int(horizon), self.dit.action_dit.latent_action_dim],
                seed=co_seed, rand_device=rand_device).to(dtype=self.torch_dtype, device=self.device)
            latent_fps = co_latent_fps if co_latent_fps is not None else co_cfg['infer_latent_fps']
            if latent_fps is not None:
                inputs_shared["co_latent_fps"] = latent_fps

        solver_method = self._resolve_solver_method(solver_method)
        solver_video = None
        solver_action = None
        solver_co = None
        if solver_method in ("unipc", "flowunipc", "uni_pc"):
            if wam_infer_mode in ("video", "video_action_joint", "video_action_condition"):
                solver_video = self._build_unipc_scheduler(
                    self.scheduler,
                    num_inference_steps=num_inference_steps,
                    sigma_shift=sigma_shift,
                )
            if wam_infer_mode in ("action", "video_action_joint"):
                solver_action = self._build_unipc_scheduler(
                    self.scheduler_action,
                    num_inference_steps=num_inference_steps,
                    sigma_shift=sigma_shift,
                )
                if use_co:
                    solver_co = self._build_unipc_scheduler(
                        self.scheduler_action, num_inference_steps=num_inference_steps, sigma_shift=sigma_shift)
        elif solver_method in ("dpm++", "dpmpp", "dpm_pp", "dpmsolver++", "dpm_solver++"):
            if wam_infer_mode in ("video", "video_action_joint", "video_action_condition"):
                solver_video = self._build_dpmpp_scheduler(
                    self.scheduler,
                    num_inference_steps=num_inference_steps,
                    sigma_shift=sigma_shift,
                )
            if wam_infer_mode in ("action", "video_action_joint"):
                solver_action = self._build_dpmpp_scheduler(
                    self.scheduler_action,
                    num_inference_steps=num_inference_steps,
                    sigma_shift=sigma_shift,
                )
                if use_co:
                    solver_co = self._build_dpmpp_scheduler(
                        self.scheduler_action, num_inference_steps=num_inference_steps, sigma_shift=sigma_shift)
        elif solver_method not in ("euler", "flowmatch", "flow_match"):
            raise NotImplementedError(f"Unsupported solver_method: {solver_method}")

        if wam_infer_mode == "action":
            return self.infer_action(
                inputs_shared,
                inputs_posi,
                inputs_nega,
                switch_DiT_boundary,
                progress_bar_cmd,
                solver_action=solver_action,
                solver_co=solver_co,
            )
        elif wam_infer_mode == "video":
            return self.infer_video(
                inputs_shared,
                inputs_posi,
                inputs_nega,
                switch_DiT_boundary,
                progress_bar_cmd,
                cfg_scale,
                cfg_merge,
                tiled,
                tile_size,
                tile_stride,
                solver_video=solver_video,
            )
        elif wam_infer_mode == "video_action_condition":
            return self.infer_video_with_action_cache(
                inputs_shared,
                inputs_posi,
                inputs_nega,
                switch_DiT_boundary,
                progress_bar_cmd,
                cfg_scale,
                cfg_merge,
                tiled,
                tile_size,
                tile_stride,
                solver_video=solver_video,
            )
        elif wam_infer_mode == "video_action_joint":
            return self.infer_video_action_joint(
                inputs_shared, 
                inputs_posi, 
                inputs_nega, 
                switch_DiT_boundary, 
                progress_bar_cmd,
                cfg_scale,
                cfg_merge,
                tiled,
                tile_size,
                tile_stride,
                solver_video=solver_video,
                solver_action=solver_action,
            )
        else:
            raise NotImplementedError("Unsupported wam infer mode: {}".format(wam_infer_mode))

        # infer action
        # *******************************************************

        # # Denoise
        # self.load_models_to_device(self.in_iteration_models)
        # models = {name: getattr(self, name) for name in self.in_iteration_models}
        # times = 0
        # for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
        #     # Switch DiT if necessary
        #     if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
        #         self.load_models_to_device(self.in_iteration_models_2)
        #         models["dit"] = self.dit2
        #     # Timestep
        #     timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
        #     # Inference
        #     noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
        #     if cfg_scale != 1.0:
        #         if cfg_merge:
        #             noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
        #         else:
        #             if 'first_frame_latents' in inputs_shared:
        #                 first_frame_latents = inputs_shared.pop('first_frame_latents')
        #             else:
        #                 first_frame_latents = None
        #             noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
        #             if first_frame_latents is not None:
        #                 inputs_shared['first_frame_latents'] = first_frame_latents
        #         noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
        #     else:
        #         noise_pred = noise_pred_posi
        #     # Scheduler
        #     inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])
        #     if "first_frame_latents" in inputs_shared:
        #         inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]
        # # # latents : [B, C, T, H, W]
        # # inputs_shared["latents"] = smooth_tensors(inputs_shared["latents"], dim=2, weights=[0.01, 0.98, 0.01])
        # # VACE (TODO: remove it)
        # if vace_reference_image is not None:
        #     inputs_shared["latents"] = inputs_shared["latents"][:, :, 1:]
        # # post-denoising, pre-decoding processing logic
        # for unit in self.post_units:
        #     inputs_shared, _, _ = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        # # Decode
        # self.load_models_to_device(['vae'])
        # video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        # video = self.vae_output_to_video(video)
        # self.load_models_to_device([])
        # return video

    def preprocess_video(self, videos, torch_dtype=None, device=None, pattern="B C T H W", min_value=-1, max_value=1):
        res = []
        """
        for video in videos:
            # Transform a list of PIL.Image to torch.Tensor
            video = [self.preprocess_image(image, torch_dtype=torch_dtype, device=device, min_value=min_value, max_value=max_value) for image in video]
            video = torch.stack(video, dim=pattern.index("T") // 2)
            res.append(video)
        # force the videos have the same frames
        min_num_frames = min([video.shape[2] for video in res])
        res = [video[:, :, :min_num_frames] for video in res]
        video = torch.cat(res, 0)
        """
        # NOTE ht: faster version of preprocessing
        # force the videos have the same frames
        min_num_frames = min([len(video) for video in videos])
        w,h = videos[0][0].size
        videos = [
            [np.asarray(img, dtype=np.uint8) for img in video[:min_num_frames]]
            for video in videos
        ]
        # Stack: [B, T, H, W, C]
        try:
            videos = np.stack(
                [np.stack(seq, axis=0) for seq in videos],
                axis=0
            )
        except Exception as e:
            # ValueError: need at least one array to stack ?
            print('video np.stack error, {} || {}'.format(e, videos))
            try:
                print('video np.stack error, ', [vi.shape for vi in videos])
            except:
                pass
            videos = np.zeros((len(videos), 1, h, w, 3), dtype=np.uint8)
        videos = torch.from_numpy(videos).permute(0, 4, 1, 2, 3).contiguous()
        # move to cuda
        videos = videos.to(dtype=torch_dtype or self.torch_dtype, device=device or self.device, non_blocking=True)
        # normalize
        videos = videos.mul_((max_value - min_value) / 255).add_(min_value)
        return videos


class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames"))

    def process(self, pipe: WanVideoPipelineACE, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}


class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("input_video", "height", "width", 'batch_size',"num_frames", "seed", "rand_device", "vace_reference_image", 'robot_action_horizon', 'action_domain'))

    def process(self, pipe: WanVideoPipelineACE, input_video, height, width, batch_size, num_frames, seed, rand_device, vace_reference_image, robot_action_horizon, action_domain=None):
        if input_video is not None:
            batch_size = len(input_video)
            length = min([(len(video) - 1) // 4 + 1 for video in input_video])
            # length = max(length, 1)
            if length < 1:
                print('Warning: empty video...')
                length = 1
        else:
            if batch_size is None:
                batch_size = 1
            else:
                batch_size = batch_size
            length = (num_frames - 1) // 4 + 1
        if vace_reference_image is not None:
            length += 1
        shape = (batch_size, pipe.vae.model.z_dim, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        # print('gen noise: seed: {} ||  shape : {} || mean: {} std: {}'.format(seed, shape, noise.mean(), noise.std()))
        if vace_reference_image is not None:
            noise = torch.concat((noise[:, :, -1:], noise[:, :, :-1]), dim=2)

        if robot_action_horizon is not None:
            action_dim = pipe.dit.action_dit.action_dim
            if getattr(pipe.dit.action_dit, 'ffn_mode', 'single') == 'dual':
                domain = normalize_action_domain(action_domain, pipe.dit.action_dit.default_action_domain)
                action_dim = (pipe.dit.action_dit.latent_action_dim if domain == 'latent'
                              else pipe.dit.action_dit.real_action_dim)
            shape = [batch_size, robot_action_horizon, action_dim]
            noise_action = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
            return {"noise": noise, "noise_action": noise_action}
        else:
            return {"noise": noise}


class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_video", "noise", "tiled", "tile_size", "tile_stride", "vace_reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipelineACE, input_video, noise, tiled, tile_size, tile_stride, vace_reference_image):
        if input_video is None:
            return {"latents": noise}
        pipe.load_models_to_device(["vae"])
        input_video = pipe.preprocess_video(input_video)
        # print(f'DBG VAE: {self.__class__.__name__} input_video: {len(input_video)}, noise: {noise.shape}, tiled:{tiled}, tile_size:{tile_size}, tile_stride:{tile_stride}, vace_reference_image:{vace_reference_image}')
        input_latents = pipe.vae.encode(input_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        
        if pipe.vae2 is not None:
            input_latents_2 = pipe.vae2.encode(input_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)

        if vace_reference_image is not None:
            vace_reference_image = pipe.preprocess_video([vace_reference_image])
            vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
            input_latents = torch.concat([vace_reference_latents, input_latents], dim=2)

            if pipe.vae2 is not None: 
                vace_reference_latents_2 = pipe.vae2.encode(vace_reference_image, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                input_latents_2 = torch.concat([vace_reference_latents_2, input_latents_2], dim=2)
        if pipe.scheduler.training:
            if pipe.vae2 is not None: 
                return {"latents": noise, "input_latents": input_latents, "input_latents_2": input_latents_2}
            else:
                return {"latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            if pipe.vae2 is not None: 
                raise NotImplementedError()
            return {"latents": latents}


class WanVideoUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params={"input_image": "input_image"},
            input_params_posi={"prompt": "prompt", "positive": "positive", "drop_visual_token_in_vlm_probs": "drop_visual_token_in_vlm_probs"},
            input_params_nega={"prompt": "negative_prompt", "positive": "positive", "drop_visual_token_in_vlm_probs": "drop_visual_token_in_vlm_probs"},
            onload_model_names=("text_encoder",)
        )

    def process(self, pipe, prompt, positive, input_image=None, drop_visual_token_in_vlm_probs=False) -> dict:
        if positive is not None and not positive:
            input_image = None
        if drop_visual_token_in_vlm_probs:
            # print('TI2V drop_visual_token_in_vlm_probs !!! ')
            input_image = None

        vlm_input_image = input_image
        if input_image is not None:
            if isinstance(input_image, (list, tuple)) and isinstance(input_image[0], (list, tuple)):
                # input_image : [ [v0_im0, v0_im1, v0_im2, v0_im3], [v1_im0, v1_im1, v1_im2, v1_im3], ... ]
                # maybe multi history frames, using first frame as input image
                vlm_input_image = [v[0] for v in input_image]

        pipe.load_models_to_device(self.onload_model_names)
        # print(f'DBG PROMPTER: {self.__class__.__name__} positive: {positive} prompt: {prompt} input_image: {input_image}')
        prompt_emb, attn_mask = pipe.prompter.encode_prompt(prompt, images=vlm_input_image, positive=positive, device=pipe.device)
        """
        NOTE: now we move this part outside in train.py, in order to switch it with other conditions
        if self.p_uncond > 0:
            uncond_mask = torch.rand(prompt_emb.shape[0], device=prompt_emb.device) > self.p_uncond
            prompt_emb = torch.where(
                uncond_mask.view(-1, 1, 1), 
                prompt_emb, 
                torch.zeros_like(prompt_emb)
            )
            if attn_mask is not None:
                attn_mask = torch.where(
                    uncond_mask.view(-1, 1),
                    attn_mask,
                    torch.zeros_like(attn_mask)
                )
        """
        return {"context": prompt_emb, "context_mask": attn_mask}


class WanVideoUnit_RobotStateEncodeToContext(PipelineUnit):
    def __init__(self
    ):
        super().__init__(
            seperate_cfg=True,
            input_params={"robot_state": "robot_state" , 'robot_state_mask': 'robot_state_mask'},
            input_params_posi={"positive": "positive", "context": "context", "context_mask": "context_mask"},
            input_params_nega={"positive": "positive", "context": "context", "context_mask": "context_mask"},
        )

    def process(self, pipe: WanVideoPipelineACE, robot_state, robot_state_mask, positive, context, context_mask):

        if robot_state is None:
            return {}
        
        if not (hasattr(pipe.dit, 'action_dit') and hasattr(pipe.dit.action_dit, 'proprio_encoder')):
            print('pipe.dit.action_dit.proprio_encoder not found')
            return {}

        if pipe.dit.action_dit.proprio_encoder.training:
            logging_once('!!! enable_grad for `robot_state_to_context`, train mode!!!')
            with torch.enable_grad():
                return process_robot_state_to_context(pipe, robot_state, robot_state_mask, positive, context, context_mask)
        else:
            logging_once('`!!! robot_state_to_context` mode is by default, no grad!!!')
            return process_robot_state_to_context(pipe, robot_state, robot_state_mask, positive, context, context_mask)


def process_robot_state_to_context(pipe, robot_state, robot_state_mask, positive, context, context_mask):
    
    assert context is not None
    context_raw_shape = context.shape

    if robot_state is None:
        return {}

    if robot_state_mask is None:
        robot_state_mask = torch.ones_like(robot_state, dtype=torch.bool, device=context.device)
    assert robot_state.shape[0] == robot_state_mask.shape[0]

    robot_state = robot_state.to(dtype=context.dtype, device=context.device)
    robot_state_mask = robot_state_mask.to(device=context.device)

    if robot_state.dim() == 2:
        # robot_state : B,D
        # robot_state_mask : B,D
        robot_state = robot_state.unsqueeze(1) # [B, D] -> [B, 1, D]
        robot_state_mask = robot_state_mask.unsqueeze(1) # [B, D] -> [B, 1, D]
    
    # use robot_state_mask before encoder to mask the robot_state
    robot_state = robot_state * robot_state_mask
    state_token_mask = (robot_state_mask.sum(dim=-1) > 0)   # [B,1]
    proprio_token = pipe.dit.action_dit.proprio_encoder(
            robot_state.to(device=context.device, dtype=context.dtype)
            ).to(dtype=context.dtype) # [B, 1, D]
    context = torch.cat([context, proprio_token], dim=1)
    # when robot_state_mask/context_mask not none, means we need to generate the context-mask
    gen_mask = (robot_state_mask is not None) or (context_mask is not None)
    if gen_mask:
        if context_mask is None:
            context_mask = torch.ones((context_raw_shape[0], context_raw_shape[1]), dtype=torch.bool, device=context.device)
        if robot_state_mask is None:
            proprio_mask = torch.ones((proprio_token.shape[0], proprio_token.shape[1]), dtype=torch.bool, device=context_mask.device)
        else:
            proprio_mask = state_token_mask.to(context.device)
        context_mask = torch.cat([context_mask, proprio_mask], dim=1)
        assert context_mask.shape[1] == context.shape[1]
    return {"context": context, "context_mask": context_mask}



class WanVideoUnit_ImageEmbedder(PipelineUnit):
    """
    Deprecated
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("image_encoder", "vae")
        )

    def process(self, pipe: WanVideoPipelineACE, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or pipe.image_encoder is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        clip_context = pipe.image_encoder.encode_image([image])
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            if pipe.dit.has_image_pos_emb:
                clip_context = torch.concat([clip_context, pipe.image_encoder.encode_image([end_image])], dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]
        
        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context, "y": y}


class WanVideoUnit_ImageEmbedderCLIP(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "height", "width"),
            onload_model_names=("image_encoder",)
        )

    def process(self, pipe: WanVideoPipelineACE, input_image, end_image, height, width):
        if input_image is None or pipe.image_encoder is None or not pipe.dit.require_clip_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        clip_context = pipe.image_encoder.encode_image([image])
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            if pipe.dit.has_image_pos_emb:
                clip_context = torch.concat([clip_context, pipe.image_encoder.encode_image([end_image])], dim=1)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context}


class WanVideoUnit_ImageEmbedderVAE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipelineACE, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        require_vae_embedding = pipe.dit.video_dit.require_vae_embedding
        if input_image is None or not require_vae_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]
        
        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"y": y}


class WanVideoUnit_ImageEmbedderFused(PipelineUnit):
    """
    Encode input image to latents using VAE. This unit is for Wan-AI/Wan2.2-TI2V-5B.
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "latents", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipelineACE, input_image, latents, height, width, tiled, tile_size, tile_stride):
        fuse_vae_embedding_in_latents = pipe.dit.video_dit.fuse_vae_embedding_in_latents

        if input_image is None or not fuse_vae_embedding_in_latents:
            return {}
        if not isinstance(input_image, (list, tuple)):
            input_image = [input_image]
        pipe.load_models_to_device(self.onload_model_names)

        if isinstance(input_image, (list, tuple)) and isinstance(input_image[0], (list, tuple)) and len(input_image[0]) > 1:
            # multi history frames, encode usine video style encoding
            resized_input_image = []
            for v in input_image:
                resized_input_image.append([vi.resize((width, height)) for vi in v])
            v = pipe.preprocess_video(resized_input_image)
            z = pipe.vae.encode(v, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

            if pipe.vae2 is not None:
                z_2 = pipe.vae2.encode(v, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        else:
            images = []
            for image in input_image:
                if isinstance(image, (list, tuple)):
                    assert len(image) == 1
                    image = image[0]
                images.append(pipe.preprocess_image(image.resize((width, height))).transpose(0, 1))
            z = pipe.vae.encode(images, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            if pipe.vae2 is not None:
                z_2 = pipe.vae2.encode(images, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        # print(f'DBG VAE: {self.__class__.__name__}')
        # print(f'DBG VAE: {self.__class__.__name__} input_image: {input_image[0].size}, latents: {latents.shape}, height: {height}, width: {width},  tiled:{tiled}, tile_size:{tile_size}, tile_stride:{tile_stride}')

        t = z.shape[2]
        latents[:, :, 0: t] = z
        if pipe.vae2 is not None:
            return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z, 'first_frame_latents_2': z_2}
        else:
            return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z}


class WanVideoUnit_FunControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("control_video", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride", "clip_feature", "y", "latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipelineACE, control_video, num_frames, height, width, tiled, tile_size, tile_stride, clip_feature, y, latents):
        if control_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        control_video = pipe.preprocess_video(control_video)
        control_latents = pipe.vae.encode(control_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        control_latents = control_latents.to(dtype=pipe.torch_dtype, device=pipe.device)
        y_dim = pipe.dit.in_dim-control_latents.shape[1]-latents.shape[1]
        if clip_feature is None or y is None:
            clip_feature = torch.zeros((1, 257, 1280), dtype=pipe.torch_dtype, device=pipe.device)
            y = torch.zeros((1, y_dim, (num_frames - 1) // 4 + 1, height//8, width//8), dtype=pipe.torch_dtype, device=pipe.device)
        else:
            y = y[:, -y_dim:]
        y = torch.concat([control_latents, y], dim=1)
        return {"clip_feature": clip_feature, "y": y}


class WanVideoUnit_FunReference(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("reference_image", "height", "width", "reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipelineACE, reference_image, height, width):
        if reference_image is None:
            return {}
        pipe.load_models_to_device(["vae"])
        reference_image = reference_image.resize((width, height))
        reference_latents = pipe.preprocess_video([reference_image])
        reference_latents = pipe.vae.encode(reference_latents, device=pipe.device)
        if pipe.image_encoder is None:
            return {"reference_latents": reference_latents}
        clip_feature = pipe.preprocess_image(reference_image)
        clip_feature = pipe.image_encoder.encode_image([clip_feature])
        return {"reference_latents": reference_latents, "clip_feature": clip_feature}


class WanVideoUnit_FunCameraControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames", "camera_control_direction", "camera_control_speed", "camera_control_origin", "latents", "input_image", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipelineACE, height, width, num_frames, camera_control_direction, camera_control_speed, camera_control_origin, latents, input_image, tiled, tile_size, tile_stride):
        if camera_control_direction is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        camera_control_plucker_embedding = pipe.dit.control_adapter.process_camera_coordinates(
            camera_control_direction, num_frames, height, width, camera_control_speed, camera_control_origin)
        
        control_camera_video = camera_control_plucker_embedding[:num_frames].permute([3, 0, 1, 2]).unsqueeze(0)
        control_camera_latents = torch.concat(
            [
                torch.repeat_interleave(control_camera_video[:, :, 0:1], repeats=4, dim=2),
                control_camera_video[:, :, 1:]
            ], dim=2
        ).transpose(1, 2)
        b, f, c, h, w = control_camera_latents.shape
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, 4, c, h, w).transpose(2, 3)
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, c * 4, h, w).transpose(1, 2)
        control_camera_latents_input = control_camera_latents.to(device=pipe.device, dtype=pipe.torch_dtype)
        
        input_image = input_image.resize((width, height))
        input_latents = pipe.preprocess_video([input_image])
        input_latents = pipe.vae.encode(input_latents, device=pipe.device)
        y = torch.zeros_like(latents).to(pipe.device)
        y[:, :, :1] = input_latents
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)

        if y.shape[1] != pipe.dit.in_dim - latents.shape[1]:
            image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)
            y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
            msk[:, 1:] = 0
            msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
            msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
            msk = msk.transpose(1, 2)[0]
            y = torch.cat([msk,y])
            y = y.unsqueeze(0)
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"control_camera_latents_input": control_camera_latents_input, "y": y}


class WanVideoUnit_SpeedControl(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("motion_bucket_id",))

    def process(self, pipe: WanVideoPipelineACE, motion_bucket_id):
        if motion_bucket_id is None:
            return {}
        motion_bucket_id = torch.Tensor((motion_bucket_id,)).to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"motion_bucket_id": motion_bucket_id}


class WanVideoUnit_VACE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("vace_video", "vace_video_mask", "vace_reference_image", "vace_scale", "height", "width", "num_frames", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(
        self,
        pipe: WanVideoPipelineACE,
        vace_video, vace_video_mask, vace_reference_image, vace_scale,
        height, width, num_frames,
        tiled, tile_size, tile_stride
    ):
        if vace_video is not None or vace_video_mask is not None or vace_reference_image is not None:
            pipe.load_models_to_device(["vae"])
            if vace_video is None:
                vace_video = torch.zeros((1, 3, num_frames, height, width), dtype=pipe.torch_dtype, device=pipe.device)
            else:
                vace_video = pipe.preprocess_video(vace_video)
            
            if vace_video_mask is None:
                vace_video_mask = torch.ones_like(vace_video)
            else:
                vace_video_mask = pipe.preprocess_video(vace_video_mask, min_value=0, max_value=1)
            
            inactive = vace_video * (1 - vace_video_mask) + 0 * vace_video_mask
            reactive = vace_video * vace_video_mask + 0 * (1 - vace_video_mask)
            inactive = pipe.vae.encode(inactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            reactive = pipe.vae.encode(reactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            vace_video_latents = torch.concat((inactive, reactive), dim=1)
            
            vace_mask_latents = rearrange(vace_video_mask[0,0], "T (H P) (W Q) -> 1 (P Q) T H W", P=8, Q=8)
            vace_mask_latents = torch.nn.functional.interpolate(vace_mask_latents, size=((vace_mask_latents.shape[2] + 3) // 4, vace_mask_latents.shape[3], vace_mask_latents.shape[4]), mode='nearest-exact')
            
            if vace_reference_image is None:
                pass
            else:
                vace_reference_image = pipe.preprocess_video([vace_reference_image])
                vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
                vace_reference_latents = torch.concat((vace_reference_latents, torch.zeros_like(vace_reference_latents)), dim=1)
                vace_video_latents = torch.concat((vace_reference_latents, vace_video_latents), dim=2)
                vace_mask_latents = torch.concat((torch.zeros_like(vace_mask_latents[:, :, :1]), vace_mask_latents), dim=2)
            
            vace_context = torch.concat((vace_video_latents, vace_mask_latents), dim=1)
            return {"vace_context": vace_context, "vace_scale": vace_scale}
        else:
            return {"vace_context": None, "vace_scale": vace_scale}


class WanVideoUnit_UnifiedSequenceParallel(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=())

    def process(self, pipe: WanVideoPipelineACE):
        if hasattr(pipe, "use_unified_sequence_parallel"):
            if pipe.use_unified_sequence_parallel:
                return {"use_unified_sequence_parallel": True}
        return {}


class WanVideoUnit_TeaCache(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
            input_params_nega={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
        )

    def process(self, pipe: WanVideoPipelineACE, num_inference_steps, tea_cache_l1_thresh, tea_cache_model_id):
        if tea_cache_l1_thresh is None:
            return {}
        return {"tea_cache": TeaCache(num_inference_steps, rel_l1_thresh=tea_cache_l1_thresh, model_id=tea_cache_model_id)}


class WanVideoUnit_CfgMerger(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)
        self.concat_tensor_names = ["context", "clip_feature", "y", "reference_latents"]

    def process(self, pipe: WanVideoPipelineACE, inputs_shared, inputs_posi, inputs_nega):
        if not inputs_shared["cfg_merge"]:
            return inputs_shared, inputs_posi, inputs_nega
        for name in self.concat_tensor_names:
            tensor_posi = inputs_posi.get(name)
            tensor_nega = inputs_nega.get(name)
            tensor_shared = inputs_shared.get(name)
            if tensor_posi is not None and tensor_nega is not None:
                inputs_shared[name] = torch.concat((tensor_posi, tensor_nega), dim=0)
            elif tensor_shared is not None:
                inputs_shared[name] = torch.concat((tensor_shared, tensor_shared), dim=0)
        inputs_posi.clear()
        inputs_nega.clear()
        return inputs_shared, inputs_posi, inputs_nega


class WanVideoUnit_S2V(PipelineUnit):
    def __init__(self):
        super().__init__(
            take_over=True,
            onload_model_names=("audio_encoder", "vae",)
        )

    def process_audio(self, pipe: WanVideoPipelineACE, input_audio, audio_sample_rate, num_frames, fps=16, audio_embeds=None, return_all=False):
        if audio_embeds is not None:
            return {"audio_embeds": audio_embeds}
        pipe.load_models_to_device(["audio_encoder"])
        audio_embeds = pipe.audio_encoder.get_audio_feats_per_inference(input_audio, audio_sample_rate, pipe.audio_processor, fps=fps, batch_frames=num_frames-1, dtype=pipe.torch_dtype, device=pipe.device)
        if return_all:
            return audio_embeds
        else:
            return {"audio_embeds": audio_embeds[0]}

    def process_motion_latents(self, pipe: WanVideoPipelineACE, height, width, tiled, tile_size, tile_stride, motion_video=None):
        pipe.load_models_to_device(["vae"])
        motion_frames = 73
        kwargs = {}
        if motion_video is not None and len(motion_video) > 0:
            assert len(motion_video) == motion_frames, f"motion video must have {motion_frames} frames, but got {len(motion_video)}"
            motion_latents = pipe.preprocess_video(motion_video)
            kwargs["drop_motion_frames"] = False
        else:
            motion_latents = torch.zeros([1, 3, motion_frames, height, width], dtype=pipe.torch_dtype, device=pipe.device)
            kwargs["drop_motion_frames"] = True
        motion_latents = pipe.vae.encode(motion_latents, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        kwargs.update({"motion_latents": motion_latents})
        return kwargs

    def process_pose_cond(self, pipe: WanVideoPipelineACE, s2v_pose_video, num_frames, height, width, tiled, tile_size, tile_stride, s2v_pose_latents=None, num_repeats=1, return_all=False):
        if s2v_pose_latents is not None:
            return {"s2v_pose_latents": s2v_pose_latents}
        if s2v_pose_video is None:
            return {"s2v_pose_latents": None}
        pipe.load_models_to_device(["vae"])
        infer_frames = num_frames - 1
        input_video = pipe.preprocess_video(s2v_pose_video)[:, :, :infer_frames * num_repeats]
        # pad if not enough frames
        padding_frames = infer_frames * num_repeats - input_video.shape[2]
        input_video = torch.cat([input_video, -torch.ones(1, 3, padding_frames, height, width, device=input_video.device, dtype=input_video.dtype)], dim=2)
        input_videos = input_video.chunk(num_repeats, dim=2)
        pose_conds = []
        for r in range(num_repeats):
            cond = input_videos[r]
            cond = torch.cat([cond[:, :, 0:1].repeat(1, 1, 1, 1, 1), cond], dim=2)
            cond_latents = pipe.vae.encode(cond, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            pose_conds.append(cond_latents[:,:,1:])
        if return_all:
            return pose_conds
        else:
            return {"s2v_pose_latents": pose_conds[0]}

    def process(self, pipe: WanVideoPipelineACE, inputs_shared, inputs_posi, inputs_nega):
        if (inputs_shared.get("input_audio") is None and inputs_shared.get("audio_embeds") is None) or pipe.audio_encoder is None or pipe.audio_processor is None:
            return inputs_shared, inputs_posi, inputs_nega
        num_frames, height, width, tiled, tile_size, tile_stride = inputs_shared.get("num_frames"), inputs_shared.get("height"), inputs_shared.get("width"), inputs_shared.get("tiled"), inputs_shared.get("tile_size"), inputs_shared.get("tile_stride")
        input_audio, audio_embeds, audio_sample_rate = inputs_shared.pop("input_audio"), inputs_shared.pop("audio_embeds"), inputs_shared.get("audio_sample_rate")
        s2v_pose_video, s2v_pose_latents, motion_video = inputs_shared.pop("s2v_pose_video"), inputs_shared.pop("s2v_pose_latents"), inputs_shared.pop("motion_video")

        audio_input_positive = self.process_audio(pipe, input_audio, audio_sample_rate, num_frames, audio_embeds=audio_embeds)
        inputs_posi.update(audio_input_positive)
        inputs_nega.update({"audio_embeds": 0.0 * audio_input_positive["audio_embeds"]})

        inputs_shared.update(self.process_motion_latents(pipe, height, width, tiled, tile_size, tile_stride, motion_video))
        inputs_shared.update(self.process_pose_cond(pipe, s2v_pose_video, num_frames, height, width, tiled, tile_size, tile_stride, s2v_pose_latents=s2v_pose_latents))
        return inputs_shared, inputs_posi, inputs_nega

    @staticmethod
    def pre_calculate_audio_pose(pipe: WanVideoPipelineACE, input_audio=None, audio_sample_rate=16000, s2v_pose_video=None, num_frames=81, height=448, width=832, fps=16, tiled=True, tile_size=(30, 52), tile_stride=(15, 26)):
        assert pipe.audio_encoder is not None and pipe.audio_processor is not None, "Please load audio encoder and audio processor first."
        shapes = WanVideoUnit_ShapeChecker().process(pipe, height, width, num_frames)
        height, width, num_frames = shapes["height"], shapes["width"], shapes["num_frames"]
        unit = WanVideoUnit_S2V()
        audio_embeds = unit.process_audio(pipe, input_audio, audio_sample_rate, num_frames, fps, return_all=True)
        pose_latents = unit.process_pose_cond(pipe, s2v_pose_video, num_frames, height, width, num_repeats=len(audio_embeds), return_all=True, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        pose_latents = None if s2v_pose_video is None else pose_latents
        return audio_embeds, pose_latents, len(audio_embeds)


class WanVideoPostUnit_S2V(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("latents", "motion_latents", "drop_motion_frames"))

    def process(self, pipe: WanVideoPipelineACE, latents, motion_latents, drop_motion_frames):
        if pipe.audio_encoder is None or motion_latents is None or drop_motion_frames:
            return {}
        latents = torch.cat([motion_latents, latents[:,:,1:]], dim=2)
        return {"latents": latents}


class TeaCache:
    def __init__(self, num_inference_steps, rel_l1_thresh, model_id):
        self.num_inference_steps = num_inference_steps
        self.step = 0
        self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = None
        self.rel_l1_thresh = rel_l1_thresh
        self.previous_residual = None
        self.previous_hidden_states = None
        
        self.coefficients_dict = {
            "Wan2.1-T2V-1.3B": [-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02],
            "Wan2.1-T2V-14B": [-3.03318725e+05, 4.90537029e+04, -2.65530556e+03, 5.87365115e+01, -3.15583525e-01],
            "Wan2.1-I2V-14B-480P": [2.57151496e+05, -3.54229917e+04,  1.40286849e+03, -1.35890334e+01, 1.32517977e-01],
            "Wan2.1-I2V-14B-720P": [ 8.10705460e+03,  2.13393892e+03, -3.72934672e+02,  1.66203073e+01, -4.17769401e-02],
        }
        if model_id not in self.coefficients_dict:
            supported_model_ids = ", ".join([i for i in self.coefficients_dict])
            raise ValueError(f"{model_id} is not a supported TeaCache model id. Please choose a valid model id in ({supported_model_ids}).")
        self.coefficients = self.coefficients_dict[model_id]

    def check(self, dit: WanModel, x, t_mod):
        modulated_inp = t_mod.clone()
        if self.step == 0 or self.step == self.num_inference_steps - 1:
            should_calc = True
            self.accumulated_rel_l1_distance = 0
        else:
            coefficients = self.coefficients
            rescale_func = np.poly1d(coefficients)
            self.accumulated_rel_l1_distance += rescale_func(((modulated_inp-self.previous_modulated_input).abs().mean() / self.previous_modulated_input.abs().mean()).cpu().item())
            if self.accumulated_rel_l1_distance < self.rel_l1_thresh:
                should_calc = False
            else:
                should_calc = True
                self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = modulated_inp
        self.step += 1
        if self.step == self.num_inference_steps:
            self.step = 0
        if should_calc:
            self.previous_hidden_states = x.clone()
        return not should_calc

    def store(self, hidden_states):
        self.previous_residual = hidden_states - self.previous_hidden_states
        self.previous_hidden_states = None

    def update(self, hidden_states):
        hidden_states = hidden_states + self.previous_residual
        return hidden_states


class TemporalTiler_BCTHW:
    def __init__(self):
        pass

    def build_1d_mask(self, length, left_bound, right_bound, border_width):
        x = torch.ones((length,))
        if border_width == 0:
            return x
        
        shift = 0.5
        if not left_bound:
            x[:border_width] = (torch.arange(border_width) + shift) / border_width
        if not right_bound:
            x[-border_width:] = torch.flip((torch.arange(border_width) + shift) / border_width, dims=(0,))
        return x

    def build_mask(self, data, is_bound, border_width):
        _, _, T, _, _ = data.shape
        t = self.build_1d_mask(T, is_bound[0], is_bound[1], border_width[0])
        mask = repeat(t, "T -> 1 1 T 1 1")
        return mask
    
    def run(self, model_fn, sliding_window_size, sliding_window_stride, computation_device, computation_dtype, model_kwargs, tensor_names, batch_size=None):
        tensor_names = [tensor_name for tensor_name in tensor_names if model_kwargs.get(tensor_name) is not None]
        tensor_dict = {tensor_name: model_kwargs[tensor_name] for tensor_name in tensor_names}
        B, C, T, H, W = tensor_dict[tensor_names[0]].shape
        if batch_size is not None:
            B *= batch_size
        data_device, data_dtype = tensor_dict[tensor_names[0]].device, tensor_dict[tensor_names[0]].dtype
        value = torch.zeros((B, C, T, H, W), device=data_device, dtype=data_dtype)
        weight = torch.zeros((1, 1, T, 1, 1), device=data_device, dtype=data_dtype)
        for t in range(0, T, sliding_window_stride):
            if t - sliding_window_stride >= 0 and t - sliding_window_stride + sliding_window_size >= T:
                continue
            t_ = min(t + sliding_window_size, T)
            model_kwargs.update({
                tensor_name: tensor_dict[tensor_name][:, :, t: t_:, :].to(device=computation_device, dtype=computation_dtype) \
                    for tensor_name in tensor_names
            })
            model_output = model_fn(**model_kwargs).to(device=data_device, dtype=data_dtype)
            mask = self.build_mask(
                model_output,
                is_bound=(t == 0, t_ == T),
                border_width=(sliding_window_size - sliding_window_stride,)
            ).to(device=data_device, dtype=data_dtype)
            value[:, :, t: t_, :, :] += model_output * mask
            weight[:, :, t: t_, :, :] += mask
        value /= weight
        model_kwargs.update(tensor_dict)
        return value


def model_fn_wan_video(
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None,
    vace: VaceWanModel = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    context_mask: torch.Tensor = None,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    reference_latents = None,
    vace_context = None,
    vace_scale = 1.0,
    audio_embeds: Optional[torch.Tensor] = None,
    motion_latents: Optional[torch.Tensor] = None,
    s2v_pose_latents: Optional[torch.Tensor] = None,
    drop_motion_frames: bool = True,
    tea_cache: TeaCache = None,
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    gradient_checkpointing_level: str = 'block',
    control_camera_latents_input = None,
    fuse_vae_embedding_in_latents: bool = False,
    first_frame_latents: Optional[torch.Tensor] = None,

    # *************************************************
    # action
    action_latents: Optional[torch.Tensor] = None,
    timestep_action: Optional[torch.Tensor] = None,
    wam_training_scheme: Optional[dict] = None,

    # *************************************************
    # fps-aware temporal RoPE (None -> original integer frame positions)
    fps: Optional[torch.Tensor] = None,
    fps_rope_base_fps: float = 16.0,
    action_fps: Optional[torch.Tensor] = None,
    action_fps_rope_base_fps: float = 30.0,
    action_rope_mode: str = 'legacy',
    video_temporal_compression_factor: float = 4.0,
    action_start_frame_offset: float = 1.0,

    # None -> read off video_dit; set explicitly to route per training mode
    restrict_history_query_to_history: Optional[bool] = None,
    action_domain: Optional[str] = None,

    # simple-wam: action tokens read all video tokens (history + one-step future)
    action_attend_video_mode_override: Optional[str] = None,
    # co-denoise: [B, T_latent, D_latent] noisy latent tokens appended after the UAS tokens
    co_latent_tokens: Optional[torch.Tensor] = None,
    co_latent_fps: Optional[torch.Tensor] = None,
    co_valid: Optional[tuple] = None,
    co_visibility: str = 'mutual',

    **kwargs,
):

    assert len(latents.shape) == 5
    # [B, C, T, H, W]
    b,c,t,h,w = latents.shape
    video_seq_len = t * h * w // dit.video_dit.patch_size[1] // dit.video_dit.patch_size[2]
    video_tokens_per_frame = h * w // dit.video_dit.patch_size[1] // dit.video_dit.patch_size[2]
    if first_frame_latents is not None:
        num_history_frames = first_frame_latents.shape[2]
    else:
        num_history_frames = 0

    scheme = normalize_wam_training_scheme(wam_training_scheme)
    if scheme.get("mode") == "action_condition" and dit.video_dit.attn_method != "flex":
        raise ValueError("wam_training_scheme mode action_condition requires video_dit.attn_method='flex'.")
    if scheme.get("_explicit", False):
        visibility = scheme["visibility"]
        video_attend_action = visibility.get("video_to_action", "none") == "all"
        action_attend_video_mode = visibility.get("action_to_video", "history")
    else:
        video_attend_action = dit.video_dit.video_attend_action
        action_attend_video_mode = dit.video_dit.action_attend_video_mode
    if action_attend_video_mode_override is not None:
        action_attend_video_mode = action_attend_video_mode_override

    if restrict_history_query_to_history is None:
        restrict_history_eff = dit.video_dit.restrict_history_query_to_history
    else:
        restrict_history_eff = bool(restrict_history_query_to_history)
        # video_dit forces this off when action queries the full video span; honouring an
        # external True there would build a mask the model was never configured for.
        if restrict_history_eff and dit.video_dit.action_attend_all_video:
            raise ValueError(
                'restrict_history_query_to_history=True conflicts with '
                'video_dit.action_attend_all_video=True'
            )

    if timestep_action is None:
        # video only forward

        attention_mask_d = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len,
            action_seq_len=0,
            video_tokens_per_frame=video_tokens_per_frame,
            num_history_frames=num_history_frames,
            device=latents.device,
            mask_types=['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
            all_atten_history = dit.video_dit.all_atten_history,
            atten_modes = dit.video_dit.atten_modes,
            window_size=dit.video_dit.window_size,
            dilated_length=dit.video_dit.dilated_length,
            flex_block_size=dit.video_dit.flex_block_size,
            attn_method=dit.video_dit.attn_method,
            restrict_history_query_to_history=restrict_history_eff,
            action_attend_all_video=dit.video_dit.action_attend_all_video,
            video_attend_action=video_attend_action,
            action_attend_video_mode=action_attend_video_mode,
        )

        pred_video = mot_infer_pure_video_dit_once(
            video_dit=dit.video_dit,
            latents=latents,
            first_frame_latents=first_frame_latents,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            timestep = timestep,
            context=context,
            context_mask=context_mask,
            attention_mask_d=attention_mask_d,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            gradient_checkpointing_level='block',
            fps=fps,
            base_fps=fps_rope_base_fps,
        )

        pred_action = None
    
    else:
        # joint forward

        action_seq_len = action_latents.shape[1]
        co_kwargs = {}
        if co_latent_tokens is not None:
            co_kwargs = dict(action_real_len=action_seq_len, co_visibility=co_visibility, co_valid=co_valid)
            action_seq_len = action_seq_len + co_latent_tokens.shape[1]
        attention_mask_d = build_mot_attention_mask_info_dict_wrapper(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            num_history_frames=num_history_frames,
            device=latents.device,
            mask_types=['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
            all_atten_history = dit.video_dit.all_atten_history,
            atten_modes = dit.video_dit.atten_modes,
            window_size=dit.video_dit.window_size,
            dilated_length=dit.video_dit.dilated_length,
            flex_block_size=dit.video_dit.flex_block_size,
            attn_method=dit.video_dit.attn_method,
            restrict_history_query_to_history=restrict_history_eff,
            action_attend_all_video=dit.video_dit.action_attend_all_video,
            video_attend_action=video_attend_action,
            action_attend_video_mode=action_attend_video_mode,
            **co_kwargs,
        )

        pred_video, pred_action = mot_infer_joint_video_action_dit_once(
            video_dit=dit.video_dit,
            action_dit=dit.action_dit,
            # *************************************************
            # shared inputs
            context = context,
            context_mask = context_mask,
            attention_mask_d = attention_mask_d,
            # *************************************************
            # video inputs
            latents = latents,
            timestep = timestep,
            fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents,
            first_frame_latents = first_frame_latents,
            # *************************************************
            # action inputs
            action_latents = action_latents,
            timestep_action = timestep_action,

            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            gradient_checkpointing_level='block',
            fps=fps,
            # as in the video-only branch: pass the configured base_fps to the temporal RoPE,
            # so the joint path does not silently fall back to the default 16.0 of mot_pre_video_dit.
            base_fps=fps_rope_base_fps,
            action_fps=action_fps,
            action_base_fps=action_fps_rope_base_fps,
            action_rope_mode=action_rope_mode,
            video_temporal_compression_factor=video_temporal_compression_factor,
            action_start_frame_offset=action_start_frame_offset,
            action_domain=action_domain,
            co_latent_tokens=co_latent_tokens,
            co_latent_fps=co_latent_fps,
        )
    return pred_video, pred_action
