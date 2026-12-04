import copy
import math
import json
import random
import sys
import os
import imageio
import numpy as np
import torch
from tqdm import tqdm
from mmengine import Config as MMConfig
import time 
import torch.distributed as dist
from PIL import Image

from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh

from megatron.core import parallel_state


from ._impl.models.utils import load_state_dict
from ._impl.utils import ModelConfig
from ._impl.pipelines.aceworld_video_3_1_pre_wam import (
    WanVideoPipelineACE as WanVideoPipelineACE_3_1_Pre_WAM,
    normalize_wam_ar_cfg,
)
from ._impl.trainers.utils import DiffusionTrainingModule, ModelLogger, launch_training_task, wan_parser
# from ._impl.trainers.unified_dataset import UnifiedDataset, LoadVideo, ImageCropAndResize, ToAbsolutePath



from ..builder import PIPELINES


from ._impl.models.aceworld_dit_3_1_pre import ACEWorldDiT as ACEWorldDiT_3_1_Pre
from ._impl.models.multi_dit_wrapper import Simple_Multi_DIT_Wrapper
from ._impl.models.utils import load_state_dict_from_safetensors


CUSTOM_DIT_D = dict(
    ACEWorldDiT_3_1_Pre=ACEWorldDiT_3_1_Pre,
    Simple_Multi_DIT_Wrapper = Simple_Multi_DIT_Wrapper,
)


WANPIPELINE_D = dict(
    WanVideoPipelineACE_3_1_Pre_WAM= WanVideoPipelineACE_3_1_Pre_WAM,
)




def parse_model_configs(model_paths, model_id_with_origin_paths, enable_fp8_training=False):
    offload_dtype = torch.float8_e4m3fn if enable_fp8_training else None
    model_configs = []
    if model_paths is not None:
        model_paths = json.loads(model_paths)
        model_configs += [ModelConfig(path=path, offload_dtype=offload_dtype) for path in model_paths]
    if model_id_with_origin_paths is not None:
        model_id_with_origin_paths = model_id_with_origin_paths.split(",")
        model_configs += [ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1], offload_dtype=offload_dtype) for i in model_id_with_origin_paths]
    return model_configs


def save_video(frames, save_path, fps, quality=9, ffmpeg_params=None):
    writer = imageio.get_writer(save_path, fps=fps, quality=quality, ffmpeg_params=ffmpeg_params)
    for frame in tqdm(frames, desc="Saving video"):
        frame = np.array(frame)
        writer.append_data(frame)
    writer.close()

def save_image(image, save_path):
    image.save(save_path)


def broadcast_time_seed():
    seed_tensor = torch.tensor(int(time.time() * 1000),
                        dtype=torch.int64,
                        device=torch.cuda.current_device()
                    )

    dist.broadcast(seed_tensor, src=0)
    return int(seed_tensor.item())

def get_cond_seed():
    kairos_cond_seed_env = os.environ.get('KAIROS_COND_SEED', 'rank_with_time').strip().lower()

    rank = torch.distributed.get_rank()
    if parallel_state.is_initialized():
        dp_rank = parallel_state.get_data_parallel_rank()
        seed_rank = dp_rank
    else:
        dp_rank = None
        seed_rank = rank

    if kairos_cond_seed_env == 'none':
        # mode -1 : using no-seed  [not recommand]
        final_cond_seed = None
        print(f'cond-seed-mode: {kairos_cond_seed_env} : seed={final_cond_seed}')

    elif kairos_cond_seed_env == 'rank_only':
        # mode -2 : ranks using diff seed(by rank) but non-random [for debug] 

        final_cond_seed = seed_rank
        print(f'cond-seed-mode:: {kairos_cond_seed_env} : seed={final_cond_seed}')

    elif kairos_cond_seed_env == 'rank_with_time':
        # mode -3 : ranks using diff seed(by rank) with time [default]
        #   while resume, seed not same with last task        

        time_seed = broadcast_time_seed()
        final_cond_seed = seed_rank + time_seed
        print(f'cond-seed-mode:: {kairos_cond_seed_env} : time_seed={time_seed}, rank_seed: {seed_rank} final_seed:{final_cond_seed}')
    
    elif kairos_cond_seed_env.startswith('manual_seed_'):
        # manual_seed_xx  [for debug] 
        manual_seed = kairos_cond_seed_env.split('manual_seed_')[-1].strip()
        try:
            manual_seed = int(manual_seed)
        except:
            pass
        final_cond_seed = manual_seed
        print(f'cond-seed-mode:: {kairos_cond_seed_env} final_seed:{final_cond_seed} {type(final_cond_seed)}')
    else:
        raise NotImplementedError()
    return final_cond_seed


def get_wam_ar_seed():
    kairos_wam_ar_seed_env = os.environ.get('KAIROS_WAM_AR_SEED', 'rank_with_time').strip().lower()

    rank = torch.distributed.get_rank()
    if parallel_state.is_initialized():
        dp_rank = parallel_state.get_data_parallel_rank()
        seed_rank = dp_rank
    else:
        dp_rank = None
        seed_rank = rank

    if kairos_wam_ar_seed_env == 'none':
        final_wam_ar_seed = None
        print(f'wam-ar-seed-mode: {kairos_wam_ar_seed_env} : seed={final_wam_ar_seed}')

    elif kairos_wam_ar_seed_env == 'rank_only':
        final_wam_ar_seed = seed_rank
        print(f'wam-ar-seed-mode:: {kairos_wam_ar_seed_env} : seed={final_wam_ar_seed}')

    elif kairos_wam_ar_seed_env == 'rank_with_time':
        time_seed = broadcast_time_seed()
        final_wam_ar_seed = seed_rank + time_seed
        print(f'wam-ar-seed-mode:: {kairos_wam_ar_seed_env} : time_seed={time_seed}, rank_seed: {seed_rank} final_seed:{final_wam_ar_seed}')

    elif kairos_wam_ar_seed_env.startswith('manual_seed_'):
        manual_seed = kairos_wam_ar_seed_env.split('manual_seed_')[-1].strip()
        try:
            manual_seed = int(manual_seed)
        except:
            pass
        final_wam_ar_seed = manual_seed
        print(f'wam-ar-seed-mode:: {kairos_wam_ar_seed_env} final_seed:{final_wam_ar_seed} {type(final_wam_ar_seed)}')
    else:
        raise NotImplementedError()
    return final_wam_ar_seed


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        pipeline_type='WanVideoPipeline',
        model_paths=None, 
        model_id_with_origin_paths=None,
        tokenizer_path=None,
        pretrained_dit=None,
        pipeline_args=dict(),
        trainable_models=None,
        lora_base_model=None,
        lora_target_modules="q,k,v,o,ffn.0,ffn.2", 
        lora_rank=32,
        lora_alpha=None,
        lora_checkpoint=None,
        unfreeze_keys_after_lora=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        gradient_checkpointing_level='block',
        extra_inputs=None,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        fsdp_shard_size=1,
        precision='bfloat16',
    ):
        super().__init__()
        # Load models

        self.device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'

        if tokenizer_path:
            print('using WAN_TOKENIZER_PATH: {}'.format(tokenizer_path))
            tokenizer_config = ModelConfig(
                path=tokenizer_path,
            )
        else:
            WAN_TOKENIZER_PATH = os.environ.get('WAN_TOKENIZER_PATH', '')
            if WAN_TOKENIZER_PATH:
                print('using WAN_TOKENIZER_PATH: {}'.format(WAN_TOKENIZER_PATH))
                tokenizer_config = ModelConfig(
                    path=WAN_TOKENIZER_PATH,
                )
            else:
                print('using default WAN_TOKENIZER_PATH: {}'.format('None'))
                # default value
                tokenizer_config = None

        if pipeline_args:
            dit_config = pipeline_args.pop('dit_config', None)
            trainable_keys=pipeline_args.pop('trainable_keys', None)
            load_dit_fn=pipeline_args.pop('load_dit_fn', None)
            save_dit_weight_only=pipeline_args.pop('save_dit_weight_only', True)
            cond_names=pipeline_args.pop('cond_names', [])
            cond_probs=pipeline_args.pop('cond_probs', [])
            sync_condition_across_ranks = pipeline_args.pop('sync_condition_across_ranks', False)
            condition_broadcast_src_rank = pipeline_args.pop('condition_broadcast_src_rank', 0)

            rm_vae_from_pipe_for_zero3 = pipeline_args.pop('rm_vae_from_pipe_for_zero3', False)
            vae_parallel = pipeline_args.pop('vae_parallel', False)

            drop_visual_token_in_vlm_probs = pipeline_args.pop('drop_visual_token_in_vlm_probs', 0.0)
            drop_text_prompt_probs = pipeline_args.pop('drop_text_prompt_probs', 0.0)

            diff_smooth_loss_at_sample = pipeline_args.pop('diff_smooth_loss_at_sample', False)
            diff_smooth_loss_at_gt = pipeline_args.pop('diff_smooth_loss_at_gt', False)
            diff_smooth_loss_at_v3 = pipeline_args.pop('diff_smooth_loss_at_v3', False)
            diff_smooth_loss_alpha_dynamic = pipeline_args.pop('diff_smooth_loss_alpha_dynamic', False)
            diff_smooth_loss_alpha = pipeline_args.pop('diff_smooth_loss_alpha', 0.0)
            diff_smooth_loss_topk = pipeline_args.pop('diff_smooth_loss_topk', 3)

            fix_first_frame_bug = pipeline_args.pop('fix_first_frame_bug', False)
            fps_rope_cfg = dict(pipeline_args.pop('fps_rope_cfg', {}) or {})
            history_mask_cfg = dict(pipeline_args.pop('history_mask_cfg', {}) or {})

            dpo_cfg = pipeline_args.pop('dpo_cfg', dict())
        else:
            dit_config = None
            trainable_keys=None
            load_dit_fn=None
            save_dit_weight_only = True

            cond_names = []
            cond_probs = []
            sync_condition_across_ranks = False
            condition_broadcast_src_rank = 0

            rm_vae_from_pipe_for_zero3 = False
            vae_parallel = False
            drop_visual_token_in_vlm_probs = 0.0
            drop_text_prompt_probs = 0.0

            diff_smooth_loss_at_sample = False
            diff_smooth_loss_at_gt = False
            diff_smooth_loss_at_v3 = False
            diff_smooth_loss_alpha_dynamic=False
            diff_smooth_loss_alpha = 0
            diff_smooth_loss_topk = 3
            fix_first_frame_bug = False
            fps_rope_cfg = {}
            history_mask_cfg = {}
            dpo_cfg = dict()
        
        self.rm_vae_from_pipe_for_zero3 = rm_vae_from_pipe_for_zero3
        self.vae_parallel = vae_parallel
        self.drop_visual_token_in_vlm_probs = drop_visual_token_in_vlm_probs
        self.drop_text_prompt_probs = drop_text_prompt_probs

        self.diff_smooth_loss_at_sample = diff_smooth_loss_at_sample
        self.diff_smooth_loss_at_gt = diff_smooth_loss_at_gt
        self.diff_smooth_loss_at_v3 = diff_smooth_loss_at_v3
        self.diff_smooth_loss_alpha_dynamic = diff_smooth_loss_alpha_dynamic
        self.diff_smooth_loss_alpha = diff_smooth_loss_alpha
        self.diff_smooth_loss_topk = diff_smooth_loss_topk
        self.fix_first_frame_bug = fix_first_frame_bug
        self.fps_rope_cfg = dict(
            enabled=False,
            base_fps=16.0,
            fps_key='vae_input_fps',
            require_for_video=True,
            action_enabled=False,
            action_fps_key='action_input_fps',
            action_fallback_fps_key='video_fps',
            action_base_fps=30.0,
            action_rope_mode='physical',
            temporal_compression_factor=4.0,
            action_start_frame_offset=1.0,
            require_for_action=True,
            log_first_steps=0,
        )
        self.fps_rope_cfg.update(fps_rope_cfg)
        if not math.isfinite(float(self.fps_rope_cfg['base_fps'])) or float(self.fps_rope_cfg['base_fps']) <= 0:
            raise ValueError('fps_rope_cfg.base_fps must be positive')
        if float(self.fps_rope_cfg.get('action_base_fps', 30.0)) <= 0:
            raise ValueError('fps_rope_cfg.action_base_fps must be positive')
        if self.fps_rope_cfg['action_rope_mode'] not in ('physical', 'legacy'):
            raise ValueError('fps_rope_cfg.action_rope_mode must be physical or legacy')
        if (self.fps_rope_cfg['action_enabled']
                and self.fps_rope_cfg['action_rope_mode'] == 'physical'):
            if not self.fps_rope_cfg['enabled']:
                raise ValueError('physical action RoPE requires video FPS-RoPE enabled')
            if float(self.fps_rope_cfg['temporal_compression_factor']) != 4.0:
                raise ValueError('Wan physical RoPE requires temporal_compression_factor=4')
            if not math.isfinite(float(self.fps_rope_cfg['action_start_frame_offset'])):
                raise ValueError('action_start_frame_offset must be finite')

        # Per-mode routing of restrict_history_query_to_history. Disabled by default so
        # single-mode training keeps reading the value off video_dit.
        self.history_mask_cfg = dict(enabled=False, per_mode={})
        self.history_mask_cfg.update(history_mask_cfg)
        _per_mode = self.history_mask_cfg.get('per_mode') or {}
        if not isinstance(_per_mode, dict):
            raise TypeError('history_mask_cfg.per_mode must be a dict of mode -> bool')
        self.history_mask_cfg['per_mode'] = {
            str(k): bool(v) for k, v in _per_mode.items()
        }
        if bool(self.history_mask_cfg['enabled']) and not self.history_mask_cfg['per_mode']:
            raise ValueError('history_mask_cfg.enabled requires a non-empty per_mode map')

        self.dpo_cfg = dpo_cfg

        self.use_dpo = self.dpo_cfg.get('use_dpo', False)
        self.dpo_ref_dit = self.dpo_cfg.get('ref_dit', '')
        self.dpo_beta = self.dpo_cfg.get('dpo_beta', 0.1)

        if self.diff_smooth_loss_at_sample and self.diff_smooth_loss_at_gt:
            raise NotImplementedError()

        assert len(cond_names) == len(cond_probs)
        if len(cond_names) == 0:
            cond_names = ['t2v', 'null2v']
            cond_probs = [0.9, 0.1]
            print(f'using default conditions: {cond_names}, probs: {cond_probs}')
        assert abs(sum(cond_probs) - 1) < 1e-5, 'cond_probs: {}'.format(cond_probs)
        
        self.cond_names = cond_names
        self.cond_probs = cond_probs
        self.sync_condition_across_ranks = sync_condition_across_ranks
        self.condition_broadcast_src_rank = condition_broadcast_src_rank

        self.save_dit_weight_only = save_dit_weight_only


        if dit_config:
            print('Init WanDiT model with config: ', dit_config)
            dit_type = dit_config.pop('dit_type')
            dit_cls = CUSTOM_DIT_D[dit_type]
            dit = dit_cls(**dit_config)
            total_params = sum(p.numel() for p in dit.parameters()) / 1e9
            print(f"Total parameters of DiT: {total_params:.3f} B")

            kairos_skip_strict_load = int(os.environ.get('KAIROS_SKIP_STRICT_LOAD', '0')) == 1
            strict_load_weight = not kairos_skip_strict_load

            if pretrained_dit:
                if load_dit_fn == 'strict_load':
                    print(f'using strict_load. Loading DiT checkpoint from {pretrained_dit}')
                    state_dict = load_state_dict_from_safetensors(
                        pretrained_dit
                    )
                    dit_state = {}
                    for k, v in state_dict.items():
                        if k.startswith('dit.'):
                            dit_state[k[len('dit.'):]] = v
                        elif k.startswith('pipe.dit.'):
                            dit_state[k[len('pipe.dit.'):]] = v
                        else:
                            dit_state[k] = v
                            
                    ret = dit.load_state_dict(dit_state, strict=strict_load_weight)
                    if len(ret.missing_keys) > 0:
                        print('loading results: missing_keys: {}'.format(ret.missing_keys))
                    if len(ret.unexpected_keys) > 0:
                        print('loading results: unexpected_keys: {}'.format(ret.unexpected_keys))
                elif load_dit_fn == 'strict_load_pt':
                    print(f'using strict_load. Loading DiT checkpoint from {pretrained_dit}')
                    state_dict = torch.load(
                        pretrained_dit, map_location='cpu'
                    )
                    dit_state = {}
                    for k, v in state_dict.items():
                        if k.startswith('pipe.dit.'):
                            dit_state[k[len('pipe.dit.'):]] = v
                    dit.load_state_dict(dit_state, strict=strict_load_weight) 
                elif load_dit_fn == 'strict_load_with_skip':
                    # TODO: hard code,should remove 
                    skip_keys = [f'blocks.{i}.self_attn' for i in range(28) if (i + 1) % 4 == 0] + ['comp_token', 'gated_delta']
                    skip_keys = []
                    state_dict_all = {}
                    for fp in pretrained_dit.split(','):
                        print(f'Loading DiT checkpoint from {fp}')
                        state_dict = load_state_dict_from_safetensors(
                            fp
                        )
                        for key, value in state_dict.items():
                            skip = False
                            for skip_key in skip_keys:
                                if skip_key in key:
                                    skip = True
                                    print(f'skip {key}')
                                    break
                            if not skip:
                                state_dict_all[key] = value
                        # if 'comp_token' in state_dict:
                        #     del state_dict['comp_token']
                        # state_dict_all.update(state_dict)
                    res = dit.load_state_dict(state_dict_all, strict=False)
                else:
                    raise NotImplementedError(load_dit_fn)

            dit = dit.bfloat16().cuda()
            pipeline_args['dit'] = dit

        if self.use_dpo:
            ref_dit = dit_cls(**dit_config)
            total_params = sum(p.numel() for p in ref_dit.parameters()) / 1e9
            print(f"Total parameters of REF DiT: {total_params:.3f} B")

            ref_dit_weight_path = self.dpo_cfg['pretrained_dit']
            state_dict = load_state_dict(ref_dit_weight_path)
            print('load ref dit weight from {} ...'.format(ref_dit_weight_path))
            ref_dit.load_state_dict(state_dict)

            for name, param in ref_dit.named_parameters():
                if param.requires_grad:
                    param.requires_grad = False
            ref_dit.requires_grad_(False)
            ref_dit.eval().bfloat16()

            pipeline_args['ref_dit'] = ref_dit
    
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, enable_fp8_training=False)
        
        pipeline_cls = WANPIPELINE_D[pipeline_type]

        self.pipe = pipeline_cls.from_pretrained(
            torch_dtype=torch.bfloat16, 
            device=self.device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            **pipeline_args,
        )
        
        if self.vae_parallel:
            self.pipe.vae.enable_parallel()
        self._register_wam_switches()
        
        self.unfreeze_keys_after_lora = unfreeze_keys_after_lora

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,trainable_keys,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint=lora_checkpoint,lora_alpha=lora_alpha,
            enable_fp8_training=False,
            unfreeze_keys_after_lora=unfreeze_keys_after_lora,
        )

        self.pipe.device='cuda'
        
        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.gradient_checkpointing_level = gradient_checkpointing_level
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        
        if isinstance(precision, str):
            self.precision = {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }[precision]
        else:
            self.precision = precision
        self.tensor_kwargs = {"device": "cuda", "dtype": self.precision}


        if fsdp_shard_size != 0 and torch.distributed.is_initialized():
            if fsdp_shard_size == -1:
                fsdp_shard_size = torch.distributed.get_world_size()
                replica_group_size = 1
            else:
                fsdp_shard_size = min(fsdp_shard_size, torch.distributed.get_world_size())
                replica_group_size = torch.distributed.get_world_size() // fsdp_shard_size
            dp_mesh = init_device_mesh(
                "cuda", (replica_group_size, fsdp_shard_size), mesh_dim_names=("replicate", "shard")
                # "cuda", (fsdp_shard_size, replica_group_size), mesh_dim_names=("replicate", "shard")
            )
            global_rank = torch.distributed.get_rank()
            cp_rank = parallel_state.get_context_parallel_rank()
            dp_rank = parallel_state.get_data_parallel_rank()

            print(f"rank: {global_rank} Using FSDP with shard size {fsdp_shard_size} | device mesh: {dp_mesh}| cp {cp_rank} | dp {dp_rank}")
            # print(f"Using FSDP with shard size {fsdp_shard_size} | device mesh: {dp_mesh}")
            self.apply_fsdp(dp_mesh)
        else:
            print("FSDP (Fully Sharded Data Parallel) is disabled.")

        # if fsdp_shard_size >1:
        #     raise NotImplementedError()
        
        self.config = MMConfig(dict(
            fsdp_shard_size = fsdp_shard_size,
            train_architecture='lora' if lora_base_model else 'base',
            ),
        )

        if self.rm_vae_from_pipe_for_zero3:
            print('move vae from pipeline for zero3 training')
            self.vae = self.pipe.vae
            if isinstance(self.vae, torch.nn.Module):
                self.vae.to(self.device)
            self.pipe.vae = None
            del self.pipe.vae

            self.zero3_training = True
        else:
            self.zero3_training = False

        self.cond_seed = get_cond_seed()
        self.cond_rng = random.Random(self.cond_seed)

        self.cond_rng_drop = random.Random(self.cond_seed)

        self.wam_ar_seed = get_wam_ar_seed()
        self.wam_ar_rng = random.Random(self.wam_ar_seed)

    def is_image_batch(self, data_batch):
        return False

    # New function, added for i4 adaption
    @property
    def net(self) -> torch.nn.Module:
        return self.pipe.dit
    
    # def state_dict(self):  # noqa: F821
    #     full_sd = super().state_dict()
    #     if self.save_dit_weight_only:
    #         # only save dit
    #         from collections import OrderedDict
    #         new_sd = OrderedDict()
    #         for name, v in full_sd.items():
    #             if 'pipe.dit.' in name:
    #                 new_sd[name] = v
    #         return new_sd
    #     else:
    #         return full_sd

    def _fully_shard(self, mesh: DeviceMesh) -> None:
        # from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy
        # offload_policy = CPUOffloadPolicy()
        # offload_policy = OffloadPolicy()

        prefix_set = set()
        for name, param in self.pipe.dit.named_parameters():
            prefix = name.split('.')[0]
            if prefix not in prefix_set:
                prefix_set.add(prefix)
        prefix_set = list(prefix_set)
        prefix_set.sort()
        
        print('sub module prefix: {}'.format(prefix_set))

        for i, block in enumerate(self.pipe.dit.blocks):
            reshard_after_forward = i < len(self.pipe.dit.blocks) - 1
            fully_shard(block, mesh=mesh, reshard_after_forward=reshard_after_forward)

        fully_shard(self.pipe.dit.head, mesh=mesh, reshard_after_forward=True)

        fully_shard(self.pipe.dit.patch_embedding, mesh=mesh, reshard_after_forward=True)
        fully_shard(self.pipe.dit.text_embedding, mesh=mesh, reshard_after_forward=True)
        fully_shard(self.pipe.dit.time_projection, mesh=mesh, reshard_after_forward=True)
        fully_shard(self.pipe.dit.time_embedding, mesh=mesh, reshard_after_forward=True)

        # if self.extra_per_block_abs_pos_emb:
        #     fully_shard(self.extra_pos_embedder, mesh=mesh, reshard_after_forward=True)
        # fully_shard(self.t_embedder, mesh=mesh, reshard_after_forward=True)

    def apply_fsdp(self, dp_mesh: DeviceMesh) -> None:
        from torch.distributed._tensor.api import DTensor

        # for name, param in self.pipe.dit.named_parameters():
        #     print('name: {} {} {} {} {}'.format(name, param.shape, param.device, param.dtype, param.requires_grad))

        self._fully_shard(mesh=dp_mesh)
        self.pipe.dit = fully_shard(self.pipe.dit, mesh=dp_mesh, reshard_after_forward=True)
        broadcast_dtensor_model_states(self.pipe.dit, dp_mesh)
        for name, param in self.pipe.dit.named_parameters():
            assert isinstance(param, DTensor), f"param should be DTensor, {name} got {type(param)}"

    def clip_grad_norm_(
        self,
        max_norm: float,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None = None,
    ) -> torch.Tensor:
        return clip_grad_norm_(
            self.pipe.dit.parameters(),
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )


    # New function, added for i4 adaption
    def on_train_start(self, memory_format: torch.memory_format = torch.preserve_format) -> None:
        for module in [self.pipe.dit, self.pipe.vae]:
            if module is not None:
                module.to(memory_format=memory_format, **self.tensor_kwargs)

    def on_after_backward(self, iteration: int = 0) -> None:
        """Hook after loss.backward() is called.

        This method is called immediately after the backward pass, allowing for custom operations
        or modifications to be performed on the gradients before the optimizer step.

        Args:
            iteration (int): Current iteration number.
        """
        pass

    def on_before_zero_grad(self,optimizer, scheduler, iteration):
        pass

    def _get_wam_ar_cfg(self):
        return normalize_wam_ar_cfg(getattr(self.pipe, 'wam_ar_cfg', None))

    def _select_wam_ar_num_chunks(self, available_chunks, cfg):
        max_chunks = min(int(cfg.get('num_chunks_max', available_chunks)), available_chunks)
        min_chunks = min(int(cfg.get('num_chunks_min', 1)), max_chunks)
        if max_chunks < 1:
            raise ValueError(f'WAM-AR requires at least one chunk, got {available_chunks}')
        if cfg.get('sample_num_chunks', True) and max_chunks > min_chunks:
            return self.wam_ar_rng.randint(min_chunks, max_chunks)
        return max_chunks

    def _build_wam_ar_view_data(self, data, target_chunk_idx, num_chunks, cfg):
        video_frames_per_chunk = int(cfg['video_frames_per_chunk'])
        action_frames_per_chunk = int(cfg['action_frames_per_chunk'])
        robot_state_frames_per_chunk = int(cfg.get('robot_state_frames_per_chunk', action_frames_per_chunk))
        vae_time_compression = int(cfg['vae_time_compression'])
        assert video_frames_per_chunk % vae_time_compression == 0

        prefix_raw_frames = (target_chunk_idx + 1) * video_frames_per_chunk + 1
        history_raw_frames = target_chunk_idx * video_frames_per_chunk + 1

        view_data = dict(data)
        view_data['_wam_ar_prepared'] = True
        view_data['video'] = [video[:prefix_raw_frames] for video in data['video']]
        view_data['wam_ar_input_image'] = [
            video[:history_raw_frames] for video in data['video']
        ]

        if 'video_mask' in data:
            view_data['video_mask'] = data['video_mask'][:, :prefix_raw_frames]

        if data.get('robot_action', None) is not None:
            action_start = target_chunk_idx * action_frames_per_chunk
            action_end = action_start + action_frames_per_chunk
            view_data['robot_action'] = data['robot_action'][:, action_start:action_end]
            if (self.fps_rope_cfg.get('action_enabled', False)
                    and self.fps_rope_cfg.get('action_rope_mode', 'physical') == 'physical'):
                # Video keeps the prefix from t=0; the sliced action chunk must
                # keep that origin too, rather than restarting its clock.
                offset = data.get('action_start_frame_offset',
                                  self.fps_rope_cfg.get('action_start_frame_offset', 1.0))
                view_data['action_start_frame_offset'] = (
                    torch.as_tensor(offset, dtype=torch.float64) + action_start)
            if 'robot_action_mask' in data:
                view_data['robot_action_mask'] = data['robot_action_mask'][:, action_start:action_end]

        robot_state = data.get('robot_state_all', data.get('robot_state', None))
        robot_state_mask = data.get('robot_state_all_mask', data.get('robot_state_mask', None))
        if robot_state is not None and getattr(robot_state, 'dim', lambda: 0)() >= 3:
            state_start = target_chunk_idx * robot_state_frames_per_chunk
            state_end = state_start + robot_state_frames_per_chunk
            state_mode = cfg.get('robot_state_mode', 'target_start')
            if state_mode == 'target_start':
                view_data['robot_state'] = robot_state[:, state_start]
                if robot_state_mask is not None:
                    view_data['robot_state_mask'] = robot_state_mask[:, state_start]
            elif state_mode == 'target_chunk':
                view_data['robot_state'] = robot_state[:, state_start:state_end]
                if robot_state_mask is not None:
                    view_data['robot_state_mask'] = robot_state_mask[:, state_start:state_end]
            elif state_mode == 'history':
                history_state_end = state_start + 1
                view_data['robot_state'] = robot_state[:, :history_state_end]
                if robot_state_mask is not None:
                    view_data['robot_state_mask'] = robot_state_mask[:, :history_state_end]
            else:
                raise ValueError(f'Invalid WAM-AR robot_state_mode: {state_mode}')
        view_data.pop('robot_state_all', None)
        view_data.pop('robot_state_all_mask', None)

        return view_data

    def _prepare_wam_ar_training_data(self, data):
        cfg = self._get_wam_ar_cfg()
        if not cfg.get('enabled', False) or data.get('_wam_ar_prepared', False):
            return data

        if data.get('use_offloaded_feature', False):
            raise NotImplementedError('WAM-AR training does not support use_offloaded_feature yet.')

        if 'video' not in data:
            raise ValueError('WAM-AR training requires video.')

        video_frames_per_chunk = int(cfg['video_frames_per_chunk'])
        action_frames_per_chunk = int(cfg['action_frames_per_chunk'])
        video_chunks = [(len(video) - 1) // video_frames_per_chunk for video in data['video']]
        chunk_limits = list(video_chunks)
        if data.get('robot_action', None) is not None:
            action_chunks = int(data['robot_action'].shape[1]) // action_frames_per_chunk
            chunk_limits.append(action_chunks)
        robot_state = data.get('robot_state_all', None)
        if robot_state is not None and getattr(robot_state, 'dim', lambda: 0)() >= 3:
            robot_state_frames_per_chunk = int(cfg.get('robot_state_frames_per_chunk', action_frames_per_chunk))
            state_chunks = int(robot_state.shape[1]) // robot_state_frames_per_chunk
            chunk_limits.append(state_chunks)
        available_chunks = min(chunk_limits)
        num_chunks = self._select_wam_ar_num_chunks(available_chunks, cfg)

        train_target_mode = cfg.get('train_target_mode', 'single_last')
        if train_target_mode == 'single_last':
            return self._build_wam_ar_view_data(
                data=data,
                target_chunk_idx=num_chunks - 1,
                num_chunks=num_chunks,
                cfg=cfg,
            )

        if train_target_mode == 'sequential_all':
            return {
                '_wam_ar_sequential': True,
                'wam_ar_cfg': cfg,
                'wam_ar_view_data_list': [
                    self._build_wam_ar_view_data(
                        data=data,
                        target_chunk_idx=target_chunk_idx,
                        num_chunks=num_chunks,
                        cfg=cfg,
                    )
                    for target_chunk_idx in range(num_chunks)
                ],
            }

        raise ValueError(f'Invalid WAM-AR train_target_mode: {train_target_mode}')

    def init_optimizer_scheduler(
        self,
        optimizer_config,
        scheduler_config,
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        """Creates the optimizer and scheduler for the model.

        Args:
            config_model (ModelConfig): The config object for the model.

        Returns:
            optimizer (torch.optim.Optimizer): The model optimizer.
            scheduler (torch.optim.lr_scheduler.LRScheduler): The optimization scheduler.
        """
        raise NotImplementedError('use tools/train.py, which builds the optimizer and scheduler')

        optimizer = instantiate(optimizer_config, model=self.pipe)
        scheduler = get_base_scheduler(optimizer, self, scheduler_config)
        return optimizer, scheduler

    def _sync_condition_across_ranks(self, cond):
        if (
            not self.sync_condition_across_ranks
            or not dist.is_available()
            or not dist.is_initialized()
            or dist.get_world_size() == 1
        ):
            return cond

        cond_names = ['t2v', 'ti2v', 'i2v', 'null2v']
        cond_to_id = {name: idx for idx, name in enumerate(cond_names)}
        if cond not in cond_to_id:
            raise ValueError(f'Unsupported condition type: {cond}')

        cond_id = torch.tensor(
            cond_to_id[cond],
            dtype=torch.int64,
            device=torch.cuda.current_device(),
        )
        dist.broadcast(cond_id, src=self.condition_broadcast_src_rank)
        return cond_names[cond_id.item()]
    

    def _register_wam_switches(self):
        """Record the Simple-WAM / co-denoise switches inside every checkpoint this run saves.

        Eval tools read them from the checkpoint itself (safetensors metadata), so the record
        follows hard links / copies and is per checkpoint. Nothing changes when both are off.
        """
        from ._impl.wam_checkpoint_meta import set_checkpoint_switches
        sw = getattr(self.pipe, 'simple_wam_cfg', None) or {}
        co = getattr(self.pipe, 'co_denoise_cfg', None) or {}
        uas = getattr(self.pipe, 'uas_input_mask_cfg', None) or {}
        set_checkpoint_switches(sw, co, uas)
        if sw.get('enabled') or co.get('enabled') or uas.get('enabled'):
            print(f'[wam_switches] checkpoints record simple_wam={sw} co_denoise={co} '
                  f'uas_input_mask={uas}')

    def forward_preprocess(self, data):
        # CFG-sensitive parameters
        data = self._prepare_wam_ar_training_data(data)
        if data.get('_wam_ar_sequential', False):
            view_inputs = [
                self.forward_preprocess(view_data)
                for view_data in data['wam_ar_view_data_list']
            ]
            return {
                'wam_ar_sequential_inputs': view_inputs,
                'wam_ar_cfg': data['wam_ar_cfg'],
            }

        use_offloaded_feature = data.get('use_offloaded_feature', False)

        if use_offloaded_feature:
            inputs_posi = { }
        else:
            inputs_posi = {
                "prompt": data["prompt"],
            }

        inputs_nega = {}
        # if torch.distributed.get_rank() % 8 == 0:
        #     try:
        #         print(f"prompt: {data['prompt'][:4]}",flush=True)
        #     except:
        #         print(f"prompt: {data['prompt']}",flush=True)
        # CFG-unsensitive parameters
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            # "height": data["video"][0].size[1],
            # "width": data["video"][0].size[0],
            # "num_frames": len(data["video"]),
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "gradient_checkpointing_level": self.gradient_checkpointing_level,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
            # "seed" : 42, # for debug
        }
        # for multi-view-loss
        for key in (
            'multi_view_fm_regions',
            'multi_view_fm_region_valid',
            'multi_view_fm_canvas_hw',
        ):
            if key in data:
                inputs_shared[key] = data[key]

        if 'seed' in inputs_shared:
            print('!!!seed is manual set, only use in debug!!!')

        if not use_offloaded_feature:
            inputs_shared['input_video'] =  data['video']
            if isinstance(data["video"][0], list):
                video_lens = [len(vi) for vi in data['video']]
                num_frames = min(video_lens)
                inputs_shared["height"] = data["video"][0][0].size[1]
                inputs_shared["width"] = data["video"][0][0].size[0]
                inputs_shared["num_frames"] = num_frames
            else:
                inputs_shared["height"] = data["video"][0].size[1]
                inputs_shared["width"] = data["video"][0].size[0]
                inputs_shared["num_frames"] = len(data["video"])
        else:
            inputs_shared.update({
                "batch_size" : len(data['feature_input_latents']),
                "num_frames" : data['num_frames'],
                "width" : data['width'],
                "height" : data['height'],
            })

        if self.rm_vae_from_pipe_for_zero3:
            inputs_shared['vae'] = self.vae

        if not use_offloaded_feature:
            # Extra inputs
            for extra_input in self.extra_inputs:
                if extra_input == "input_image":
                    if data.get('wam_ar_input_image', None) is not None:
                        inputs_shared["input_image"] = data['wam_ar_input_image']
                    else:
                        inputs_shared["input_image"] = [video[0] for video in data['video']]
                elif extra_input == "end_image":
                    inputs_shared["end_image"] = data["video"][-1]
                elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                    inputs_shared[extra_input] = data[extra_input][0]
                else:
                    inputs_shared[extra_input] = data[extra_input]
        else:
            for extra_input in self.extra_inputs:
                if extra_input == "input_image":
                    inputs_shared["input_image"] = None
                elif extra_input == "end_image":
                    raise NotImplementedError()
                elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                    raise NotImplementedError()
                else:
                    raise NotImplementedError()


        if data.get('condition_type', ''):
            cond = data['condition_type']
        else:
            # NOTE: randomly select T2V, I2V, TI2V, null2V
            # cond_names = ['t2v', 'i2v', 'ti2v', 'null2v']
            # cond_probs = [0.5, 0.2, 0.2, 0.1]
            mode_cond_cfg = data.get('mode_cond_cfg') or {}
            cond_names = mode_cond_cfg.get('cond_names', self.cond_names)
            cond_probs = mode_cond_cfg.get('cond_probs', self.cond_probs)
            cond = self.cond_rng.choices(cond_names, weights=cond_probs, k=1)[0]

        drop_text_prompt_probs = (
            data.get('mode_cond_cfg') or {}
        ).get('drop_text_prompt_probs', self.drop_text_prompt_probs)
        drop_visual_token_in_vlm_probs = (
            data.get('mode_cond_cfg') or {}
        ).get('drop_visual_token_in_vlm_probs', self.drop_visual_token_in_vlm_probs)

        if data.get('_wam_ar_prepared', False) and self._get_wam_ar_cfg().get('force_ti2v', True):
            cond = 'ti2v'

        cond = self._sync_condition_across_ranks(cond)

        # print('rank: {} cond: {}'.format(dist.get_rank(), cond))

        if not use_offloaded_feature:
            batch_size = len(data['video'])
            if cond in ['t2v', 'null2v']:
                # remove extra input_image
                del inputs_shared['input_image']
            elif cond in ['i2v', 'ti2v']:
                if len(data['video'][0]) == 1:
                    # image can only use t2v and null2v
                    cond = 't2v'
                    del inputs_shared['input_image']
                if cond == 'i2v':
                    inputs_posi['prompt'] = [' ' for _ in range(batch_size)]
            else:
                raise NotImplementedError()
        else:
            batch_size = len(data['feature_input_latents'])

        # print('rank: {} final cond: {}'.format(dist.get_rank(), cond))

        text_prompt_dropped = False
        if cond in ['t2v', 'ti2v']:
            text_prompt_dropped = self.cond_rng_drop.random() < drop_text_prompt_probs
            if text_prompt_dropped and not use_offloaded_feature:
                inputs_posi['prompt'] = ['' for _ in range(batch_size)]

        vlm_image_dropped = False
        if cond in ['i2v', 'ti2v']:
            vlm_image_dropped = self.cond_rng_drop.random() < drop_visual_token_in_vlm_probs
            inputs_posi['drop_visual_token_in_vlm_probs'] = vlm_image_dropped

        zero_vlm_context = (
            cond in ['null2v']
            or (cond == 't2v' and text_prompt_dropped)
            or (cond == 'i2v' and vlm_image_dropped)
            or (cond == 'ti2v' and text_prompt_dropped and vlm_image_dropped)
        )

        # robot state and action
        # Domain metadata is opt-in: legacy experiments keep the old default.
        # Dense batches must be homogeneous; dataset identity may still vary.
        if 'action_domain' in data or 'action_supervision_type' in data:
            from ._impl.models.multi_dit_wrapper import normalize_action_domain
            inputs_shared['action_domain'] = normalize_action_domain(
                data.get('action_domain', data.get('action_supervision_type')),
                getattr(getattr(self.pipe.dit, 'action_dit', None), 'default_action_domain', 'real'),
            )
        if 'robot_state' in data:
            # robot_state: [B, Dim-state]
            inputs_shared['robot_state'] = data['robot_state'].to(self.precision)
            inputs_shared['robot_state_mask'] = data.get('robot_state_mask', None)
        if 'robot_action' in data:
            # robot_action: [B, T, Dim-action]
            inputs_shared['robot_action'] = data['robot_action'].to(self.precision)
            inputs_shared['robot_action_horizon'] = data['robot_action'].shape[1]
            inputs_shared['robot_action_mask'] = data['robot_action_mask']
        if 'video_mask' in data:
            assert cond == 'ti2v'
            inputs_shared['video_mask'] = data['video_mask']
        # co-denoise paired latent (consumed by training_loss only when co_denoise_cfg is enabled)
        if data.get('co_latent_action', None) is not None:
            inputs_shared['co_latent_action'] = data['co_latent_action'].to(self.precision)
            inputs_shared['co_latent_valid'] = data['co_latent_valid']
            if data.get('co_latent_mask', None) is not None:
                inputs_shared['co_latent_mask'] = data['co_latent_mask']
            if data.get('co_latent_fps', None) is not None:
                inputs_shared['co_latent_fps'] = torch.as_tensor(
                    data['co_latent_fps'], device=self.device, dtype=torch.float32).reshape(-1)
        # Pipeline units will automatically process the input parameters.
        for unit in self.pipe.units:
            unit_name = unit.__class__.__name__
            
            if use_offloaded_feature:
                if unit_name == 'WanVideoUnit_PromptEmbedder':
                    inputs_posi['context'] = data['feature_context']
                    inputs_posi['context_mask'] = data['feature_context_mask']
                    if zero_vlm_context:
                        inputs_posi['context'].zero_()
                        if inputs_posi['context_mask'] is not None:
                            inputs_posi['context_mask'].zero_()
                    continue
                if unit_name == 'WanVideoUnit_InputVideoEmbedder':
                    inputs_shared['latents'] = inputs_shared['noise']
                    inputs_shared['input_latents'] = data['feature_input_latents']
                    continue
                if unit.__class__.__name__ == 'WanVideoUnit_ImageEmbedderFused':
                    if hasattr(self.pipe.dit, 'fuse_vae_embedding_in_latents'):
                        fuse_vae_embedding_in_latents = self.pipe.dit.fuse_vae_embedding_in_latents
                    else:
                        assert hasattr(self.pipe.dit, 'video_dit')
                        fuse_vae_embedding_in_latents = self.pipe.dit.video_dit.fuse_vae_embedding_in_latents
                    if fuse_vae_embedding_in_latents and data.get('feature_first_frame_latents', None) is not None :
                        latents = inputs_shared['latents']
                        z = data['feature_first_frame_latents']
                        his_t = z.shape[2]
                        latents[:, :, 0: his_t] = z
                        inputs_shared['latents'] = latents
                        inputs_shared['fuse_vae_embedding_in_latents'] = True
                        inputs_shared['first_frame_latents'] = z
                        continue
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
            if unit_name == 'WanVideoUnit_PromptEmbedder' and zero_vlm_context:
                inputs_posi['context'].zero_()
                if inputs_posi['context_mask'] is not None:
                    inputs_posi['context_mask'].zero_()

        if self.use_dpo:
            inputs_shared['data_dpo_flags'] = data['feature_dpo_flags']

        extra_d = dict()
        if self.diff_smooth_loss_at_sample :
            extra_d['diff_smooth_loss_at_sample'] = self.diff_smooth_loss_at_sample
            extra_d['diff_smooth_loss_alpha'] = self.diff_smooth_loss_alpha
            extra_d['diff_smooth_loss_topk'] = self.diff_smooth_loss_topk

        if self.diff_smooth_loss_at_gt :
            extra_d['diff_smooth_loss_at_gt'] = self.diff_smooth_loss_at_gt
            extra_d['diff_smooth_loss_alpha'] = self.diff_smooth_loss_alpha
            extra_d['diff_smooth_loss_topk'] = self.diff_smooth_loss_topk

        if self.diff_smooth_loss_at_v3 :
            extra_d['diff_smooth_loss_at_v3'] = self.diff_smooth_loss_at_v3
            extra_d['diff_smooth_loss_alpha'] = self.diff_smooth_loss_alpha
            extra_d['diff_smooth_loss_topk'] = self.diff_smooth_loss_topk

        if self.diff_smooth_loss_alpha_dynamic:
            extra_d['diff_smooth_loss_alpha_dynamic'] = self.diff_smooth_loss_alpha_dynamic

        if self.fix_first_frame_bug:
            extra_d['fix_first_frame_bug'] = self.fix_first_frame_bug
        
        if self.use_dpo:
            extra_d['dpo_beta'] = self.dpo_beta

        if bool(self.fps_rope_cfg.get('enabled', False)):
            fps_key = str(self.fps_rope_cfg.get('fps_key', 'vae_input_fps'))
            video_fps = data.get(fps_key)
            if video_fps is None and fps_key != 'video_fps':
                video_fps = data.get('video_fps')
            if video_fps is None:
                if bool(self.fps_rope_cfg.get('require_for_video', True)) and int(
                    inputs_shared['num_frames']
                ) > 1:
                    raise KeyError(f'FPS-RoPE requires video batch key {fps_key!r} or \'video_fps\'')
            else:
                video_fps = torch.as_tensor(
                    video_fps, device=self.device, dtype=torch.float32
                ).reshape(-1)
                if video_fps.numel() != batch_size:
                    raise ValueError(
                        f'FPS-RoPE expected {batch_size} FPS values, got '
                        f'{video_fps.numel()}'
                    )
                if not bool(torch.isfinite(video_fps).all()) or not bool(
                    (video_fps > 0).all()
                ):
                    raise ValueError('FPS-RoPE values must be finite and positive')
                extra_d['fps'] = video_fps
                extra_d['fps_rope_base_fps'] = float(
                    self.fps_rope_cfg.get('base_fps', 16.0)
                )

        has_action = 'robot_action' in data and data['robot_action'] is not None
        if has_action and bool(self.fps_rope_cfg.get('action_enabled', False)):
            physical_rope = self.fps_rope_cfg['action_rope_mode'] == 'physical'
            if physical_rope and 'fps' not in extra_d:
                raise ValueError('physical action RoPE requires the video FPS metadata')
            primary_key = str(self.fps_rope_cfg.get('action_fps_key', 'action_input_fps'))
            fallback_key = str(
                self.fps_rope_cfg.get('action_fallback_fps_key', 'video_fps')
            )
            if fallback_key == 'vae_input_fps':
                raise ValueError(
                    'action_fallback_fps_key must not be vae_input_fps for Action RoPE'
                )
            action_fps_raw = data.get(primary_key)
            if action_fps_raw is None:
                action_fps_raw = data.get(fallback_key)
            if action_fps_raw is None:
                if physical_rope or bool(self.fps_rope_cfg.get('require_for_action', True)):
                    raise KeyError(
                        f'Action FPS-RoPE requires batch key {primary_key!r} or '
                        f'{fallback_key!r}'
                    )
            else:
                action_fps = torch.as_tensor(
                    action_fps_raw, device=self.device, dtype=torch.float32
                ).reshape(-1)
                if action_fps.numel() != batch_size:
                    raise ValueError(
                        f'Action FPS-RoPE expected {batch_size} FPS values, got '
                        f'{action_fps.numel()}'
                    )
                if not bool(torch.isfinite(action_fps).all()) or not bool(
                    (action_fps > 0).all()
                ):
                    raise ValueError(
                        'Action FPS-RoPE values must be finite and positive'
                    )
                extra_d['action_fps'] = action_fps
                extra_d['action_fps_rope_base_fps'] = float(
                    self.fps_rope_cfg.get('action_base_fps', 30.0)
                )
                extra_d['action_rope_mode'] = self.fps_rope_cfg['action_rope_mode']
                extra_d['video_temporal_compression_factor'] = float(
                    self.fps_rope_cfg['temporal_compression_factor'])
                extra_d['action_start_frame_offset'] = data.get(
                    'action_start_frame_offset', self.fps_rope_cfg['action_start_frame_offset'])

        if 'training_mode' in data:
            extra_d['training_mode'] = data['training_mode']
        if 'video_only_loss_weight' in data:
            extra_d['video_only_loss_weight'] = data['video_only_loss_weight']
        if 'sample_data_domain' in data:
            domains = data['sample_data_domain']
            if isinstance(domains, str):
                domains = [domains]
            extra_d['sample_data_domain'] = [str(item) for item in domains]

        if bool(self.history_mask_cfg.get('enabled', False)):
            per_mode = self.history_mask_cfg['per_mode']
            training_mode = data.get('training_mode')
            if training_mode is None:
                raise KeyError(
                    'history_mask_cfg.enabled requires batch key \'training_mode\''
                )
            if training_mode not in per_mode:
                raise KeyError(
                    f'history_mask_cfg.per_mode has no entry for training_mode='
                    f'{training_mode!r}; known modes: {sorted(per_mode)}'
                )
            extra_d['restrict_history_query_to_history'] = per_mode[training_mode]

        return {**inputs_shared, **inputs_posi, **extra_d}

    @staticmethod
    def _fps_values_for_log(tensor_or_scalar) -> list[float]:
        if tensor_or_scalar is None:
            return []
        if isinstance(tensor_or_scalar, torch.Tensor):
            vals = tensor_or_scalar.detach().reshape(-1).tolist()
        else:
            vals = [float(tensor_or_scalar)]
        return sorted(set(round(float(v), 6) for v in vals))

    def _maybe_log_fps_rope(self, data, inputs) -> None:
        log_first = int(self.fps_rope_cfg.get('log_first_steps', 0))
        if log_first <= 0:
            return
        if not dist.is_initialized() or dist.get_rank() != 0:
            return
        step_idx = int(getattr(self, '_fps_rope_local_step', 0))
        if step_idx >= log_first:
            return

        parts = [f'[fps-rope step {step_idx + 1}/{log_first}]']
        video_enabled = bool(self.fps_rope_cfg.get('enabled', False))
        if video_enabled and 'fps' in inputs:
            v_base = float(inputs.get('fps_rope_base_fps', 16.0))
            v_fps = self._fps_values_for_log(inputs['fps'])
            v_scales = [round(v_base / f, 6) for f in v_fps] if v_fps else []
            v_cached = (
                len(v_fps) == 1 and abs(v_fps[0] - v_base) < 1e-6
            ) if v_fps else False
            parts.append(
                f'video fps={v_fps} base={v_base} scale={v_scales} '
                f'path={"cached" if v_cached else "dynamic"}'
            )
        elif video_enabled:
            parts.append('video fps=missing')

        has_action = 'robot_action' in data and data['robot_action'] is not None
        action_enabled = bool(self.fps_rope_cfg.get('action_enabled', False))
        if has_action and action_enabled and 'action_fps' in inputs:
            physical_rope = inputs.get('action_rope_mode') == 'physical'
            a_base = (float(inputs['fps_rope_base_fps']) if physical_rope
                      else float(inputs.get('action_fps_rope_base_fps', 30.0)))
            units_per_second = (a_base / float(inputs['video_temporal_compression_factor'])
                                if physical_rope else a_base)
            a_fps = self._fps_values_for_log(inputs['action_fps'])
            a_scales = [round(units_per_second / f, 6) for f in a_fps] if a_fps else []
            a_cached = (
                not physical_rope and len(a_fps) == 1 and abs(a_fps[0] - a_base) < 1e-6
            ) if a_fps else False
            primary_key = str(self.fps_rope_cfg.get('action_fps_key', 'action_input_fps'))
            source = primary_key if data.get(primary_key) is not None else str(
                self.fps_rope_cfg.get('action_fallback_fps_key', 'video_fps')
            )
            seq_len = int(data['robot_action'].shape[1])
            parts.append(
                f'action src={source} fps={a_fps} base={a_base} scale={a_scales} '
                f'seq_len={seq_len} path={"cached" if a_cached else "dynamic"} '
                f'layout={"T,0,0" if physical_rope else "1D"} '
                f'units_per_second={units_per_second} '
                f'start_offset={self._fps_values_for_log(inputs.get("action_start_frame_offset", 0.0))}'
            )
        elif has_action and action_enabled:
            parts.append('action fps=missing')

        print(' '.join(parts), flush=True)
        self._fps_rope_local_step = step_idx + 1
    
    def forward(self, data, inputs=None):
        # *********************************************
        # debug code  remove later
        # if not hasattr(self,'step_idx'):
        #     self.step_idx = 0
        # rank = torch.distributed.get_rank()
        # world_size = torch.distributed.get_world_size()
        # import mmengine
        # if self.step_idx < 100:
        #     save_path = '{}/data_{:04d}_{:03d}_{:03d}.pkl'.format(tmp_dir, self.step_idx, rank, world_size)
        #     if os.path.exists(save_path):
        #         data = mmengine.load(save_path)
        #     else:
        #         mmengine.dump(data, save_path)
        # else:
        #     raise NotImplementedError()
        # self.step_idx += 1
        # debug code
        # *********************************************
        device = torch.cuda.current_device()
        data = {k: v.to(device) if isinstance(v,torch.Tensor) else v for k,v in data.items()}

        if hasattr(self.pipe,'use_offloaded_feature') and self.pipe.use_offloaded_feature:
            BS = len(data['feature_input_latents'])
            L = data['num_frames']
            W = data['width']
            H = data['height']
            curr_bucket = [BS, H, W, L]
        else:
            BS = len(data['video'])
            L = len(data['video'][0])
            W,H = data['video'][0][0].size
            curr_bucket = [BS, H, W, L]

        if torch.distributed.get_rank() % 8 == 0:
            print('curr_bucket: {}'.format(curr_bucket))
        curr_bucket = '_'.join([str(vi) for vi in curr_bucket])

        # Append the namespaced dataset_name suffix (if any) so the per-step
        # training log shows which task category this batch belongs to, e.g.
        #   bucket: 2_256_256_81__video_robot_with_action
        ds_name = data.get('curr_group_name', '')
        if isinstance(ds_name, (list, tuple)):
            ds_name = ds_name[0] if len(ds_name) > 0 else ''
        if ds_name:
            curr_bucket = f"{curr_bucket}__{ds_name}"
        with torch.no_grad():
            if inputs is None:
                inputs = self.forward_preprocess(data)

        self._maybe_log_fps_rope(data, inputs)
    
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}



        loss = self.pipe.training_loss(**models, **inputs)
        
        output_batch = dict(
            loss= loss,
            curr_bucket = curr_bucket,
        )
        if hasattr(self.pipe, 'last_loss_metrics') and isinstance(self.pipe.last_loss_metrics, dict):
            output_batch.update(self.pipe.last_loss_metrics)
        return output_batch, loss

    def training_step(self, data_batch, data_batch_idx):
        # return self.forward({}, inputs=data_batch)
        return self.forward(data_batch)



@PIPELINES.register_module()
class DiffSynth_WanVideoPipeline(torch.nn.Module):


    def __init__(
        self,
        config=MMConfig(dict(
            exec_mode='train',
            model_paths=None, 
            model_id_with_origin_paths=None,
            tokenizer_path=None,
            trainable_models=None,
            pretrained_dit='',
            pipeline_args=None,

            # lora setting
            lora_base_model=None,
            lora_target_modules="q,k,v,o,ffn.0,ffn.2",
            lora_rank=32, 
            lora_alpha=None,
            lora_checkpoint=None,
            unfreeze_keys_after_lora=None,
            
            # gradient_checkpointing setting
            use_gradient_checkpointing=True,
            use_gradient_checkpointing_offload=False,
            gradient_checkpointing_level='block',
            extra_inputs=None,
            max_timestep_boundary=1.0,
            min_timestep_boundary=0.0,

            fsdp_shard_size=1,
        )),
        torch_dtype=torch.bfloat16,
        device="cuda",

    ):
        super().__init__()
        
        self._init_config = config

        exec_mode = config.exec_mode
        model_paths = config.model_paths
        model_id_with_origin_paths = config.model_id_with_origin_paths
        tokenizer_path = config.tokenizer_path
        trainable_models = config.trainable_models
        
        # lora setting
        lora_base_model = config.lora_base_model
        lora_target_modules = config.lora_target_modules
        lora_rank = config.lora_rank
        lora_alpha = config.get('lora_alpha', None)
        lora_checkpoint = config.lora_checkpoint
        unfreeze_keys_after_lora = config.get('unfreeze_keys_after_lora', None)

        pretrained_dit = config.get('pretrained_dit',None)
        pipeline_args = config.get('pipeline_args',dict())
        pipeline_type = config.get('pipeline_type','WanVideoPipeline')
        
        

        # gradient_checkpointing setting
        use_gradient_checkpointing = config.use_gradient_checkpointing
        use_gradient_checkpointing_offload = config.use_gradient_checkpointing_offload
        gradient_checkpointing_level = config.get('gradient_checkpointing_level', 'block')
        extra_inputs = config.extra_inputs
        max_timestep_boundary = config.max_timestep_boundary
        min_timestep_boundary = config.min_timestep_boundary

        fsdp_shard_size = config.fsdp_shard_size

        # TODO: merge model load 

        if exec_mode == 'train':
            self.model = WanTrainingModule(
                pipeline_type=pipeline_type,
                model_paths=model_paths,
                model_id_with_origin_paths=model_id_with_origin_paths,
                tokenizer_path=tokenizer_path,
                pretrained_dit=pretrained_dit,
                pipeline_args=pipeline_args,
                trainable_models=trainable_models,
                lora_base_model=lora_base_model,
                lora_target_modules=lora_target_modules,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_checkpoint=lora_checkpoint,
                unfreeze_keys_after_lora=unfreeze_keys_after_lora,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                gradient_checkpointing_level=gradient_checkpointing_level,
                extra_inputs=extra_inputs,
                max_timestep_boundary=max_timestep_boundary,
                min_timestep_boundary=min_timestep_boundary,
                fsdp_shard_size=fsdp_shard_size,
                precision=torch_dtype,
            )
        else:
            if tokenizer_path:
                print('using WAN_TOKENIZER_PATH: {}'.format(tokenizer_path))
                tokenizer_config = ModelConfig(
                    path=tokenizer_path,
                )
            else:
                WAN_TOKENIZER_PATH = os.environ.get('WAN_TOKENIZER_PATH', '')
                if WAN_TOKENIZER_PATH:
                    print('using WAN_TOKENIZER_PATH: {}'.format(WAN_TOKENIZER_PATH))
                    tokenizer_config = ModelConfig(
                        path=WAN_TOKENIZER_PATH,
                    )
                else:
                    print('using default WAN_TOKENIZER_PATH: {}'.format('Wan-AI/Wan2.1-T2V-1.3B'))
                    # default value
                    tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/*")

            if pipeline_args:
                dit_config = pipeline_args.pop('dit_config', None)
                trainable_keys=pipeline_args.pop('trainable_keys', None)
                load_dit_fn=pipeline_args.pop('load_dit_fn', None)
                cond_names=pipeline_args.pop('cond_names', [])
                cond_probs=pipeline_args.pop('cond_probs', [])

                rm_vae_from_pipe_for_zero3 = pipeline_args.pop('rm_vae_from_pipe_for_zero3', False)
                vae_parallel = pipeline_args.pop('vae_parallel', False)

                for key in ['diff_smooth_loss_at_sample', 'diff_smooth_loss_at_gt', 'diff_smooth_loss_at_v3', 'diff_smooth_loss_alpha_dynamic', 'diff_smooth_loss_alpha', 'diff_smooth_loss_topk', 'fix_first_frame_bug']:
                    _ = pipeline_args.pop(key, None)
            else:
                dit_config = None
                trainable_keys=None
                load_dit_fn=None
                cond_names = None
                cond_probs = None

                rm_vae_from_pipe_for_zero3=False
                vae_parallel=False
            
            self.vae_parallel = vae_parallel

            if dit_config:
                print('Init WanDiT model with config: ', dit_config)
                dit_type = dit_config.pop('dit_type')
                dit_cls = CUSTOM_DIT_D[dit_type]
                dit = dit_cls(**dit_config)
                total_params = sum(p.numel() for p in dit.parameters()) / 1e9
                print(f"Total parameters of DiT: {total_params:.3f} B")

                if pretrained_dit:
                    if load_dit_fn == 'strict_load':
                        print(f'using strict_load. Loading DiT checkpoint from {pretrained_dit}')
                        state_dict = load_state_dict_from_safetensors(
                            pretrained_dit
                        )
                        dit_state = {}
                        for k, v in state_dict.items():
                            if k.startswith('dit.'):
                                dit_state[k[len('dit.'):]] = v
                            elif k.startswith('pipe.dit.'):
                                dit_state[k[len('pipe.dit.'):]] = v
                            else:
                                dit_state[k] = v
                        dit.load_state_dict(dit_state, strict=True)
                        del dit_state, state_dict
                    elif load_dit_fn == 'strict_load_pt':
                        print(f'using strict_load. Loading DiT checkpoint from {pretrained_dit}')
                        state_dict = torch.load(
                            pretrained_dit, map_location='cpu'
                        )
                        dit_state = {}
                        for k, v in state_dict.items():
                            if k.startswith('pipe.dit.'):
                                dit_state[k[len('pipe.dit.'):]] = v
                        dit.load_state_dict(dit_state, strict=True)
                    elif load_dit_fn == 'strict_load_with_skip':
                        # TODO: hard code,should remove 
                        skip_keys = [f'blocks.{i}.self_attn' for i in range(28) if (i + 1) % 4 == 0] + ['comp_token', 'gated_delta']
                        skip_keys = []
                        state_dict_all = {}
                        for fp in pretrained_dit.split(','):
                            print(f'Loading DiT checkpoint from {fp}')
                            state_dict = load_state_dict_from_safetensors(
                                fp
                            )
                            for key, value in state_dict.items():
                                skip = False
                                for skip_key in skip_keys:
                                    if skip_key in key:
                                        skip = True
                                        print(f'skip {key}')
                                        break
                                if not skip:
                                    state_dict_all[key] = value
                            # if 'comp_token' in state_dict:
                            #     del state_dict['comp_token']
                            # state_dict_all.update(state_dict)
                        res = dit.load_state_dict(state_dict_all, strict=False)
                    else:
                        raise NotImplementedError()
                    
                dit = dit.bfloat16().cuda()
                pipeline_args['dit'] = dit

            pipeline_cls = WANPIPELINE_D[pipeline_type]

            model_configs = parse_model_configs(model_paths, model_id_with_origin_paths, enable_fp8_training=False)

            self.pipe = pipeline_cls.from_pretrained(
                torch_dtype=torch.bfloat16, 
                device="cuda",
                model_configs=model_configs,
                tokenizer_config=tokenizer_config,
                **pipeline_args,
            )

            if self.vae_parallel:
                self.pipe.vae.enable_parallel()

            # self.pipe.enable_vram_management()

            total_params = sum(p.numel() for p in self.pipe.parameters()) / 1e9
            print(f"Total parameters of the whole model: {total_params:.3f} B")

    def __call__(self, **kwargs):

        save_path = kwargs.pop('save_path', '~/tmp.mp4')
        save_fps = kwargs.pop('save_fps', 24)

        raw_prompt = kwargs.pop('raw_prompt', '')
        raw_image = copy.deepcopy(kwargs['input_image'])

        if 'input_image' in kwargs and isinstance(kwargs['input_image'], str):
            # if input_image is a path, load it
            image = Image.open(kwargs['input_image'])
            kwargs['input_image'] = [image]

        pipe_out = self.pipe(**kwargs)

        if not isinstance(pipe_out, dict):
            video_pred = pipe_out
            action_pred = None
        else:
            video_pred = pipe_out.get('video', None)
            action_pred = pipe_out.get('action', None)

        base_dir = os.path.dirname(save_path)
        if not os.path.exists(base_dir):
            os.makedirs(base_dir, exist_ok=True)

        if parallel_state.is_initialized():
            is_save_rank = parallel_state.get_context_parallel_rank() == 0
        else:
            is_save_rank = True

        if video_pred is not None:
            video = video_pred
            if len(video) == 1:
                save_path = save_path.replace('.mp4', '.jpg')

            if is_save_rank:
                if len(video) == 1:
                    save_image(video[0], save_path)
                else:
                    save_video(video, save_path, fps=save_fps, quality=5)
            
                # save meta info of generation
                kwargs.pop('robot_state', None)
                kwargs.pop('robot_action', None)
                kwargs.pop('robot_action_horizon', None)
                kwargs.pop('robot_state_mask', None)
                meta_info = copy.deepcopy(kwargs)
                for rope_meta_key in ('fps', 'action_fps', 'fps_rope_base_fps',
                                      'action_start_frame_offset'):
                    if isinstance(meta_info.get(rope_meta_key), torch.Tensor):
                        meta_info[rope_meta_key] = meta_info[rope_meta_key].detach().cpu().tolist()
                meta_info.pop('input_image', None)
                meta_info['save_fps'] = save_fps
                meta_info['raw_prompt'] = raw_prompt
                meta_info['input_image'] = raw_image  if isinstance(raw_image, (str, type(None))) else '{}'.format(type(raw_image))
                meta_info['save_path'] = save_path
                meta_save_path = save_path + '.meta.json'
                with open(meta_save_path, 'w') as f:
                    json.dump(meta_info, f, indent=4, ensure_ascii=False)
        
        if action_pred is not None:
            print(f'action_pred: {action_pred.shape}')

        # if dist.is_initialized():
        #     dist.barrier(device_ids=[torch.cuda.current_device()])

        return save_path,action_pred

    def training_step(self, data_batch, data_batch_idx):
        pass

    @torch.no_grad()
    def validation_step(self, data_batch):
        pass
