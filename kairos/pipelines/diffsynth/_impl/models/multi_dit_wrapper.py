from collections import defaultdict
import sys
import os
import json
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch._dynamo as dynamo

dynamo.config.cache_size_limit = 4096
dynamo.config.accumulated_cache_size_limit = 4096

from safetensors import safe_open
from einops import rearrange
from torch.nn.attention.flex_attention import flex_attention

from .aceworld_dit import ACEWorldDiT
from .aceworld_dit import split_forward_gather_backward_sp, sync_grad_sp, gather_forward_split_backward_sp
from .aceworld_dit_3_1_pre import ACEWorldDiT as ACEWorldDiT_3_1_Pre
from .aceworld_dit_3_1_pre import freqs_cis_at_positions
from .action_physical_rope import build_action_physical_rope
from .action_domains import (normalize_action_domain, extract_dit_state, CoDenoiseDomain,
                             prepare_action_pretrained_state)
from .wan_video_mix_dit import MixWanModel
from kairos.pipelines.diffsynth._impl.fla_local.models.utils import Cache as fla_Cahce

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

CUSTOM_DIT_D = dict(
    MixWanModel=MixWanModel,
    ACEWorldDiT=ACEWorldDiT,
    ACEWorldDiT_3_1_Pre=ACEWorldDiT_3_1_Pre,
)


# The formal recipe historically used max-autotune. It is expensive for a
# previously unseen dynamic shape and can hold one distributed rank in Triton
# compilation long enough for its peers to hit the process-group timeout.
# Keep max-autotune as the default for compatibility, with a task-level escape
# hatch for first-run compilation.
_FLEX_COMPILE_MODE = os.environ.get("KAIROS_FLEX_COMPILE_MODE", "max-autotune").strip()
if _FLEX_COMPILE_MODE not in {"default", "max-autotune", "max-autotune-no-cudagraphs"}:
    raise ValueError(
        "KAIROS_FLEX_COMPILE_MODE must be default, max-autotune, "
        "or max-autotune-no-cudagraphs"
    )

_FLEX_SAFE_DEFAULT = os.environ.get("KAIROS_FLEX_SAFE_DEFAULT", "0").strip().lower() in ("1", "true", "yes")
_FLEX_SAFE_DEFAULT_PATCHED = False

# Nodes sharing an inductor cache dir must not tear each other's autotune .best_config files.
if os.environ.get("KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE", "1").strip().lower() in ("1", "true", "yes"):
    from kairos.commons.inductor_atomic_autotune_cache import install as _install_atomic_autotune_cache
    _install_atomic_autotune_cache()


def _patch_flex_default_backward_config():
    """Avoid PyTorch 2.6/A800's invalid 8-warp FlexAttention default.

    The patch is process-local and applied before the first compiled call.
    Keeping max-autotune disabled for this mode avoids compiling all 20
    backward candidates on every new dynamic shape.
    """
    global _FLEX_SAFE_DEFAULT_PATCHED
    if not _FLEX_SAFE_DEFAULT or _FLEX_SAFE_DEFAULT_PATCHED:
        return
    try:
        import importlib
        # Importing the leaf module directly during torch._inductor package
        # initialization causes a circular import in this environment.
        import torch._inductor.compile_fx  # noqa: F401
        flex_kernel = importlib.import_module("torch._inductor.kernel.flex_attention")
        original = flex_kernel._get_default_config_bwd
        if getattr(original, "_kairos_safe_default", False):
            _FLEX_SAFE_DEFAULT_PATCHED = True
            return

        def safe_default(query):
            config = original(query)
            if config[2] == 8:
                config = (config[0], config[1], 4, config[3])
            return config

        safe_default._kairos_safe_default = True
        flex_kernel._get_default_config_bwd = safe_default
        _FLEX_SAFE_DEFAULT_PATCHED = True
        print("[flex-attn] patched A800 backward default to 4 warps", flush=True)
    except Exception as exc:
        raise RuntimeError("Failed to install safe FlexAttention backward default") from exc
@torch.compile(dynamic=False, mode=_FLEX_COMPILE_MODE)
def flex_attn_compiled(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        score_mod = None,
        block_mask = None,
        scale = None,
        enable_gqa= False,
        return_lse = False,
        kernel_options = None,):

    return flex_attention(query=query, key=key, value=value, block_mask=block_mask, score_mod=score_mod, scale=scale, enable_gqa=enable_gqa, return_lse=return_lse, kernel_options=kernel_options)

def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor, 
    num_heads: int,
    ctx_mask: Optional[torch.Tensor] = None, 
    window_size=(-1,-1),
    compatibility_mode=False, 
    attn_method='flex',
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
):

    return_clone = True if attn_method == 'flex' and (use_gradient_checkpointing or use_gradient_checkpointing_offload) else False

    if use_gradient_checkpointing_offload:
        with torch.autograd.graph.save_on_cpu():
            return torch.utils.checkpoint.checkpoint(
                real_flash_attention,
                q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, window_size=window_size,
                compatibility_mode=compatibility_mode, attn_method=attn_method,return_clone=return_clone,
                use_reentrant=False,
            )
    elif use_gradient_checkpointing:
        return torch.utils.checkpoint.checkpoint(
            real_flash_attention,
            q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, window_size=window_size,
            compatibility_mode=compatibility_mode, attn_method=attn_method,return_clone=return_clone,
            use_reentrant=False,
        )
    else:
        return real_flash_attention(
            q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, window_size=window_size,
            compatibility_mode=compatibility_mode, attn_method=attn_method,return_clone=return_clone)

def real_flash_attention(
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_heads: int,
        ctx_mask: Optional[torch.Tensor] = None,
        window_size=(-1,-1),
        compatibility_mode=False,
        attn_method='flex',
        return_clone=False):

    if compatibility_mode or attn_method =='torch_compat':
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
        return x
    
    elif attn_method == 'flex':
        _patch_flex_default_backward_config()
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        # Static short-query decoding can save a padded LSE batch stride,
        # while the PyTorch 2.6 backward kernel assumes it is contiguous.
        # Use the standard FlexAttention forward for short training calls.
        # Keep long-query and inference calls on their existing code path.
        needs_short_backward = (
            q.device.type == "cuda"
            and q.shape[-2] < 128
            and torch.is_grad_enabled()
            and (q.requires_grad or k.requires_grad or v.requires_grad)
        )
        if needs_short_backward:
            x = flex_attn_compiled(
                query=q, key=k, value=v, block_mask=ctx_mask,
                kernel_options={"FORCE_USE_FLEX_ATTENTION": True},
            )
        else:
            x = flex_attn_compiled(query=q, key=k, value=v, block_mask=ctx_mask)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
        if not return_clone:
            return x
        else:
            return x.clone()
    elif attn_method == 'flash':
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(
            q, k, v, window_size=window_size,
        )
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
        return x
    else:
        raise NotImplementedError("only compatibility_mode & flex supported !!! curr attn_method: {}".format(attn_method))


class Simple_Multi_DIT_Wrapper(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        for dit_name, dit_config in kwargs.items():
            dit_config = dict(dit_config)  # Keep reusable experiment configs intact.
            dit_type = dit_config.pop('dit_type')

            pretrained_path = dit_config.pop('pretrained_path', '')
            pretrained_strict = dit_config.pop('pretrained_strict', None)
            adapter_policy = dit_config.pop('pretrained_adapter_policy', 'legacy')
            if adapter_policy not in ('legacy', 'action_only'):
                raise ValueError(f'Invalid pretrained_adapter_policy: {adapter_policy!r}')
            if pretrained_strict is not None and not isinstance(pretrained_strict, bool):
                raise TypeError(
                    "pretrained_strict must be bool or None, "
                    f"got {type(pretrained_strict).__name__}"
                )

            env_strict = os.environ.get('KAIROS_ENSURE_LOAD_STRICT', '0')
            if env_strict not in {'0', '1'}:
                raise ValueError(
                    "KAIROS_ENSURE_LOAD_STRICT must be 0 or 1, "
                    f"got {env_strict!r}"
                )
            env_force_strict = env_strict == '1'

            dit_cls = CUSTOM_DIT_D[dit_type]
            dit = dit_cls(**dit_config)
            total_params = sum(p.numel() for p in dit.parameters()) / 1e9
            print(f"Total parameters of {dit_name} DiT: {total_params:.3f} B")


            if pretrained_path != '':
                print('loading pretrained weights from {} for {}'.format(pretrained_path, dit_name))
                if pretrained_path.endswith('.pth') or pretrained_path.endswith('.pt'):
                    ckpt = torch.load(pretrained_path, map_location='cpu')
                elif pretrained_path.endswith('.safetensors'):
                    ckpt = {}
                    with safe_open(pretrained_path, framework="pt", device='cpu') as f:
                        for k in f.keys():
                            ckpt[k] = f.get_tensor(k)
                else:
                    raise ValueError('Unsupported pretrained file format: {}'.format(pretrained_path))

                is_dual = getattr(dit, 'ffn_mode', 'single') == 'dual'
                checked_action = is_dual or adapter_policy == 'action_only'
                if checked_action:
                    if not getattr(dit, 'is_action_model', False):
                        raise ValueError('action_only checkpoint policy requires an Action DiT')
                    dit_state, report = prepare_action_pretrained_state(
                        dit, extract_dit_state(ckpt, dit_name),
                        allow_adapter_resize=adapter_policy == 'action_only',
                        strict_audit=env_force_strict,
                    )
                    dit.load_state_dict(dit_state, strict=False)
                    dit.pretrained_load_report = report
                    print(f'[{dit_name}] validated action initialization: {report}')
                    setattr(self, dit_name, dit)
                    continue

                # Latest LPS files use video_dit/action_dit namespaces. The
                # existing baseline filtering below still handles older files.
                if dit_name in ('video', 'action') and any(
                    k.startswith((f'{dit_name}_dit.', f'pipe.dit.{dit_name}_dit.',
                                  f'dit.{dit_name}_dit.')) for k in ckpt
                ):
                    ckpt = extract_dit_state(ckpt, dit_name)
                
                other_dit_names = [n for n in kwargs.keys() if n != dit_name]
                other_dit_prefixes = []
                for n in other_dit_names:
                    other_dit_prefixes.extend([
                        'pipe.dit.{}.'.format(n),
                        'dit.{}.'.format(n),
                        '{}.'.format(n),
                    ])

                dit_state = {}
                for k, v in ckpt.items():
                    if k.startswith('pipe.dit.{}.'.format(dit_name)):
                        dit_state[k[len('pipe.dit.{}.'.format(dit_name)):]] = v
                    elif k.startswith('dit.{}.'.format(dit_name)):
                        dit_state[k[len('dit.{}.'.format(dit_name)):]] = v
                    elif k.startswith('{}.'.format(dit_name)):
                        dit_state[k[len('{}.'.format(dit_name)):]] = v
                    else:
                        if any(k.startswith(p) for p in other_dit_prefixes):
                            continue
                        dit_state[k] = v

                model_state = dit.state_dict()
                shape_mismatched = []
                for k in list(dit_state.keys()):
                    if k in model_state and dit_state[k].shape != model_state[k].shape:
                        shape_mismatched.append(
                            (k, tuple(dit_state[k].shape), tuple(model_state[k].shape)))
                        del dit_state[k]
                if shape_mismatched:
                    print(f'[{dit_name}] Skipped {len(shape_mismatched)} shape-mismatched keys (will be randomly initialized):')
                    for name, ckpt_shape, model_shape in shape_mismatched:
                        print(f'  {name}: ckpt {ckpt_shape} -> model {model_shape}')

                # The environment variable forces a mode; an explicit config comes next; otherwise keep the automatic policy.
                if env_force_strict:
                    strict = True
                elif pretrained_strict is not None:
                    strict = pretrained_strict
                else:
                    strict = not shape_mismatched
                missing, unexpected = dit.load_state_dict(dit_state, strict=strict)
                print('missing keys: {}'.format(missing))
                print('unexpected keys: {}'.format(unexpected))

            setattr(self, dit_name, dit)

        total_params = sum(p.numel() for p in self.parameters()) / 1e9
        print(f"Total parameters of Simple_Multi_DIT_Wrapper: {total_params:.3f} B")

    def forward(self, x):
        raise NotImplementedError()



# *************************************************************************************
# mot code

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)



def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


# ***************************
# dit-block part1: beforce self-attn

def dit_block_forward_get_qkv(
        dit_block,
        tokens: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
    ):
    
    if use_gradient_checkpointing_offload:
        with torch.autograd.graph.save_on_cpu():
            return torch.utils.checkpoint.checkpoint(
                real_dit_block_forward_get_qkv,
                dit_block,
                tokens,
                freqs,
                t_mod,
                use_reentrant=False,
            )
    elif use_gradient_checkpointing:
        return torch.utils.checkpoint.checkpoint(
            real_dit_block_forward_get_qkv,
            dit_block,
            tokens,
            freqs,
            t_mod,
            use_reentrant=False,
        )
    else:
        return real_dit_block_forward_get_qkv(dit_block, tokens, freqs, t_mod)


def real_dit_block_forward_get_qkv(
    dit_block,
    tokens: torch.Tensor,
    freqs: torch.Tensor,
    t_mod: torch.Tensor,
):
    has_seq = len(t_mod.shape) == 4
    chunk_dim = 2 if has_seq else 1
    len_t_mod_shape = len(t_mod.shape)

    block = dit_block
    x = tokens

    scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
        block.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
    if has_seq:
        scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
            scale_msa.squeeze(2), shift_msa.squeeze(2), gate_msa.squeeze(2),
            scale_mlp.squeeze(2), shift_mlp.squeeze(2), gate_mlp.squeeze(2),
        )

    use_seq_parallel = block.use_seq_parallel
    if (not block.is_first_block) and use_seq_parallel:
        full_x = gather_forward_split_backward_sp(x, block.context_group)
    else:
        full_x = x

    input_x = modulate(block.self_attn_norm(full_x), shift_msa, scale_msa)

    if block.use_linear_attn:
        # chunk_size = 10240  # tune to the available GPU memory
        if input_x.shape[1] > block.gated_delta_chunk_size:
            cache = fla_Cahce.from_legacy_cache()
            outputs = []
            for start in range(0, input_x.shape[1], block.gated_delta_chunk_size):
                x_chunk = input_x[:, start:start+block.gated_delta_chunk_size, :]
                out_chunk, _, cache = block.gated_delta(
                    x_chunk,
                    past_key_values=cache,
                    use_cache=True
                )
                outputs.append(out_chunk)
            attn_out = torch.cat(outputs, dim=1)
        else:
            attn_out, _, _ = block.gated_delta(input_x)
        
        q = None
        k = None
        v = None
        gated_delta_out = attn_out
    else:
        q, k, v= block.self_attn.get_atten_qkv(input_x, f=None, freqs=freqs, L=None)
        gated_delta_out = None
    return q, k, v, full_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, gated_delta_out, len_t_mod_shape


# ***************************
# dit-block part3: after self-attn [cross-atten & ffn]


def dit_block_forward_cross_ffn(
    dit_block,
    residual_x: torch.Tensor,
    gate_msa: torch.Tensor,
    shift_mlp: torch.Tensor,
    scale_mlp: torch.Tensor,
    gate_mlp: torch.Tensor,
    atten_out: list[int],
    context : torch.Tensor,
    context_mask : torch.Tensor,
    len_t_mod_shape: int,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    action_domain=None,
):
    if use_gradient_checkpointing_offload:
        with torch.autograd.graph.save_on_cpu():
            return torch.utils.checkpoint.checkpoint(
                real_dit_block_forward_cross_ffn,
                dit_block,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                atten_out,
                context,
                context_mask,
                len_t_mod_shape,
                action_domain,
                use_reentrant=False,
            )
    elif use_gradient_checkpointing:
        return torch.utils.checkpoint.checkpoint(
            real_dit_block_forward_cross_ffn,
            dit_block,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            atten_out,
            context,
            context_mask,
            len_t_mod_shape,
            action_domain,
            use_reentrant=False,
        )
    else:
        return real_dit_block_forward_cross_ffn(
            dit_block,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            atten_out,
            context,
            context_mask,
            len_t_mod_shape,
            action_domain,
        )

def real_dit_block_forward_cross_ffn(
    dit_block,
    residual_x: torch.Tensor,
    gate_msa: torch.Tensor,
    shift_mlp: torch.Tensor,
    scale_mlp: torch.Tensor,
    gate_mlp: torch.Tensor,
    atten_out: list[int],
    context : torch.Tensor,
    context_mask : torch.Tensor,
    len_t_mod_shape: int,
    action_domain=None,
):

    block = dit_block

    if not block.use_linear_attn:
        atten_out = block.self_attn.o(atten_out)
    else:
        # GATED
        pass

    full_x = block.gate(residual_x, gate_msa, atten_out)
    use_seq_parallel = block.use_seq_parallel
    if use_seq_parallel:
        distributed_x = split_forward_gather_backward_sp(full_x, block.context_group)
    else:
        distributed_x = full_x
    if use_seq_parallel:
        start_idx = block.context_group_rank * distributed_x.shape[1]
        end_idx = (block.context_group_rank + 1) * distributed_x.shape[1]

    # cross-attention
    distributed_input_x = block.cross_attn_norm(distributed_x)

    if block.use_seq_parallel and context.requires_grad:
        # context = sync_grad_sp('context', context, self.context_group)
        shift_mlp = sync_grad_sp('shift_mlp', shift_mlp, block.context_group)
        scale_mlp = sync_grad_sp('scale_mlp', scale_mlp, block.context_group)
        gate_mlp = sync_grad_sp('gate_mlp', gate_mlp, block.context_group)
    attn_out = block.cross_attn(distributed_input_x, context, attn_mask=context_mask)
    distributed_x = distributed_x + attn_out

    if len_t_mod_shape == 4 and use_seq_parallel:
        # t_mod: [1,6944 * N, 6,2560]
        # distributed_x: [1,6944,2560]
        # shift_mlp & shift_mlp: [1,6944 * N,2560]
        distributed_input_x = modulate(block.ffn_norm(distributed_x), shift_mlp[:, start_idx:end_idx,:], scale_mlp[:, start_idx:end_idx,:])
        # print(f't_mod: {t_mod.shape} || distributed_input_x: {distributed_input_x.shape} distributed_x : {distributed_x.shape} shift_mlp: {shift_mlp.shape} scale_mlp: {scale_mlp.shape}')
    else:
        # t_mod: [1,6,2560]
        # distributed_x: [1,6944,2560]
        # shift_mlp & shift_mlp: [1, 1 ,2560]
        distributed_input_x = modulate(block.ffn_norm(distributed_x), shift_mlp, scale_mlp)
        # print(f't_mod: {t_mod.shape} || distributed_input_x: {distributed_input_x.shape} distributed_x : {distributed_x.shape} shift_mlp: {shift_mlp.shape} scale_mlp: {scale_mlp.shape}')
    
    if getattr(block, 'ffn_mode', 'single') == 'dual':
        distributed_ffn_out = block.ffn_forward(distributed_input_x, action_domain)
    else:
        distributed_ffn_out = block.ffn(distributed_input_x)

    if len_t_mod_shape == 4 and use_seq_parallel:
        distributed_x = block.gate(distributed_x, gate_mlp[:, start_idx:end_idx,:], distributed_ffn_out)
    else:
        distributed_x = block.gate(distributed_x, gate_mlp, distributed_ffn_out)

    if block.is_last_block and use_seq_parallel:
        full_x = gather_forward_split_backward_sp(distributed_x, block.context_group)
        x = full_x
    else:
        x = distributed_x

    return x


def self_attention_swa_wrapper(
    *,
    q,
    k,
    v,
    num_heads,
    ctx_mask,
    extra_attn_info,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    attn_method):
    if attn_method == 'flex':
        attn_out = flash_attention(
            q=q,
            k=k,
            v=v,
            num_heads=num_heads,
            ctx_mask=ctx_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method='flex',
        )
    elif attn_method == 'flash':
        video_tokens_per_frame = extra_attn_info['video_tokens_per_frame']
        window_size = extra_attn_info['window_size']
        assert window_size > 0
        real_window_size = (video_tokens_per_frame*window_size, video_tokens_per_frame*window_size)
        attn_out = flash_attention(
            q=q,
            k=k,
            v=v,
            num_heads=num_heads,
            ctx_mask=None, 
            window_size=real_window_size,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method='flash',
        )    
    else:
        raise NotImplementedError('not supported attn_method: {} !!!'.format(attn_method))
    return attn_out


def self_attention_dswa_wrapper(
    *,
    q,
    k,
    v,
    num_heads,
    ctx_mask,
    extra_attn_info,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    attn_method):

    if attn_method == 'flex':
        attn_out = flash_attention(
            q=q,
            k=k,
            v=v,
            num_heads=num_heads,
            ctx_mask=ctx_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method='flex',
        )
    elif attn_method == 'flash':
        tokens_per_frame = extra_attn_info['video_tokens_per_frame']
        dilated_length = extra_attn_info['dilated_length']
        window_size = extra_attn_info['window_size']
        seq_len = extra_attn_info['dswa_seq_len'] # video seq len

        assert seq_len % tokens_per_frame == 0, "seq_len should be divisible by tokens_per_frame"
        assert seq_len == q.shape[1], "seq_len should be equal to the second dimension of q"

        use_dilated = dilated_length > 1 and seq_len // (dilated_length * tokens_per_frame) > 1

        assert window_size > 0
        real_window_size = (tokens_per_frame*window_size, tokens_per_frame*window_size)

        L = tokens_per_frame
        if use_dilated:
            assert seq_len % L == 0, "L should equal to the num of tokens per frame"
            pad_len = dilated_length * L - seq_len % (dilated_length * L)
            if pad_len != 0:
                q = F.pad(q, (0, 0, 0, pad_len))
                k = F.pad(k, (0, 0, 0, pad_len))
                v = F.pad(v, (0, 0, 0, pad_len))
            # [b (n l) c] -> [(b l) n c]
            q = rearrange(q, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            k = rearrange(k, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            v = rearrange(v, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)

        attn_out = flash_attention(
            q=q,
            k=k,
            v=v,
            num_heads=num_heads,
            ctx_mask=None,
            window_size=real_window_size,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method='flash',
        )
        if use_dilated:
            attn_out = rearrange(attn_out, "(b d) (n l) c -> b (n d l) c", l=L, d=dilated_length)
            if pad_len != 0:
                attn_out = attn_out[:, :-pad_len]

    else:
        raise NotImplementedError('not supported attn_method: {} !!!'.format(attn_method))
    return attn_out


def self_attention_fa_wrapper(
    q,
    k,
    v,
    num_heads,
    ctx_mask,
    extra_attn_info,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    attn_method):
    if attn_method == 'flex':
        attn_out = flash_attention(
            q=q,
            k=k,
            v=v,
            num_heads=num_heads,
            ctx_mask=ctx_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method='flex',
        )
    elif attn_method == 'flash':
        window_size = extra_attn_info['window_size']
        assert window_size <= 0
        real_window_size = (-1, -1)
        attn_out = flash_attention(
            q=q,
            k=k,
            v=v,
            num_heads=num_heads,
            ctx_mask=None, 
            window_size=real_window_size,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method='flash',
        )    
    else:
        raise NotImplementedError('not supported attn_method: {} !!!'.format(attn_method))
    return attn_out


def self_attention_with_mask_wrapper(
    q,
    k,
    v,
    num_heads,
    ctx_mask,
    extra_attn_info,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    attn_method):
    if attn_method != "flex":
        raise NotImplementedError("self_attention_with_mask_wrapper requires flex attention.")
    return self_attention_fa_wrapper(
        q=q,
        k=k,
        v=v,
        num_heads=num_heads,
        ctx_mask=ctx_mask,
        extra_attn_info=extra_attn_info,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        attn_method=attn_method,
    )


def self_attention_video_action_mixed_wrapper(
    *,
    q_chunks,
    k_chunks,
    v_chunks,
    num_heads,
    ctx_mask,
    extra_attn_info,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    block_type,
    attn_method):
    if attn_method == 'flex':
        # mix attention ['video', 'action']
        q_cat = torch.cat(q_chunks, dim=1)
        k_cat = torch.cat(k_chunks, dim=1)
        v_cat = torch.cat(v_chunks, dim=1)
        attn_out = flash_attention(
            q=q_cat,
            k=k_cat,
            v=v_cat,
            num_heads=num_heads,
            ctx_mask=ctx_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method='flex',
        )
    elif attn_method == 'flash':
        # split mixed attention to two part

        assert len(q_chunks) == len(k_chunks) == len(v_chunks) == 2, "only two chunks are supported for mixed attention, but got {}".format(len(q_chunks)) 
        q_video = q_chunks[0]
        k_video = k_chunks[0]
        v_video = v_chunks[0]

        q_action = q_chunks[1]
        k_action = k_chunks[1]
        v_action = v_chunks[1]

        #  1. video part: video-video 
        if block_type == 'SWA':
            video_attn_out = self_attention_swa_wrapper(
                q=q_video,
                k=k_video,
                v=v_video,
                num_heads=num_heads,
                ctx_mask=ctx_mask,
                extra_attn_info=extra_attn_info,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                attn_method=attn_method,
            )
        elif block_type == 'DSWA':
            video_attn_out = self_attention_dswa_wrapper(
                q=q_video,
                k=k_video,
                v=v_video,
                num_heads=num_heads,
                ctx_mask=ctx_mask,
                extra_attn_info=extra_attn_info,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                attn_method=attn_method,
            )
        elif block_type == 'FA':
            video_attn_out = self_attention_fa_wrapper(
                q=q_video,
                k=k_video,
                v=v_video,
                num_heads=num_heads,
                ctx_mask=ctx_mask,
                extra_attn_info=dict(window_size=-1),
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                attn_method=attn_method,
            )
        else:
            raise NotImplementedError('not supported attn_method: {} !!!'.format(attn_method))

        #  2.action part: action-action & action-[video_history + action]
        video_tokens_per_frame = extra_attn_info['video_tokens_per_frame']
        num_history_frames = extra_attn_info['num_history_frames']
        num_history_token = video_tokens_per_frame * num_history_frames

        k_video_history = k_video[:,:num_history_token]
        v_video_history = v_video[:,:num_history_token]
        k_mixed = torch.cat([k_video_history, k_action], dim=1)
        v_mixed = torch.cat([v_video_history, v_action], dim=1)
        action_attn_out = self_attention_fa_wrapper(
            q=q_action,
            k=k_mixed,
            v=v_mixed,
            num_heads=num_heads,
            ctx_mask=ctx_mask,
            extra_attn_info=dict(window_size=-1), # reset window_size while action, cause action is FA
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method=attn_method,
        )
        attn_out = torch.cat([video_attn_out, action_attn_out], dim=1)
    return attn_out



# ***************************
# video-dit pre

def video_time_modulation_per_sample(dit, first_frame_latents, latents, timestep):
    """[sw-per-sample] Separated-timestep video time modulation with one future timestep per sample.

    timestep: [B]. History tokens get timestep 0, future tokens timestep[b] (as the scalar path does per batch).
    Embeds each distinct value once and gathers per token. Returns t [B, N, dim], t_mod [B, N, 6, dim] and the
    per-token timesteps [B, N].
    """
    tokens_per_frame = latents.shape[3] * latents.shape[4] // 4
    hist = first_frame_latents.shape[2] * tokens_per_frame
    fut = (latents.shape[2] - first_frame_latents.shape[2]) * tokens_per_frame
    ts = timestep.reshape(-1).to(device=latents.device, dtype=latents.dtype)
    assert ts.numel() == latents.shape[0], (ts.shape, latents.shape)
    values, inverse = torch.unique(ts, return_inverse=True)
    table = torch.cat([torch.zeros(1, dtype=ts.dtype, device=ts.device), values])
    t_table = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, table))
    mod_table = dit.time_projection(t_table)
    index = torch.cat([torch.zeros(ts.numel(), hist, dtype=torch.long, device=ts.device),
                       (inverse + 1).view(-1, 1).expand(-1, fut)], dim=1)
    return t_table[index], mod_table[index].unflatten(2, (6, dit.dim)), table[index]


def mot_pre_video_dit(
    dit,
    first_frame_latents,
    latents,
    context,
    context_mask,
    timestep=None,
    fuse_vae_embedding_in_latents=False,
    fps=None,
    base_fps=16.0,
    ):

    with torch.amp.autocast('cuda', dtype=torch.float32):
        if (dit.seperated_timestep and fuse_vae_embedding_in_latents and torch.is_tensor(timestep)
                and timestep.numel() > 1 and bool((timestep.reshape(-1) != timestep.reshape(-1)[0]).any())):
            # Simple-WAM mixed batch: per-sample future-video timesteps. A batch whose timesteps are all equal
            # (inference, single-draw training batches) keeps the scalar path below, bitwise as before.
            t, t_mod, timestep = video_time_modulation_per_sample(dit, first_frame_latents, latents, timestep)
        elif dit.seperated_timestep and fuse_vae_embedding_in_latents:

            if timestep is None:
                # all latents are history frames
                assert first_frame_latents is not None, 'predict future video, should set timestep'
                assert (latents.shape[2] - first_frame_latents.shape[2]) == 0, 'predict future video, should set timestep'
                timestep = 0
            elif torch.is_tensor(timestep) and timestep.numel() > 1:
                # Uniform [B] batch (mixed batches took the per-sample branch above): one shared value.
                timestep = timestep.reshape(-1)[0]

            timestep = torch.concat([
                torch.zeros((first_frame_latents.shape[2], latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device),
                torch.ones((latents.shape[2] - first_frame_latents.shape[2], latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device) * timestep
            ]).flatten()
            t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
            t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
        else:
            t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
            t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    t = t.to(dtype=latents.dtype)
    t_mod = t_mod.to(dtype=latents.dtype)
    timestep = timestep.to(dtype=latents.dtype)

    context = dit.text_embedding(context)

    x = latents
    x, (f, h, w) = dit.patchify(x, None)
    grid_size = (f, h, w)

    tokens_per_frame = h * w

    # Temporal axis RoPE. By default (fps is None) we use integer frame positions
    # [0, 1, ..., f-1] (the original behavior). When `fps` is provided, positions are
    # scaled to reflect real time relative to `base_fps` (Qwen3VL / Cosmos3-style fps
    # modulation). With the Wan VAE temporal-compression factor identical for base and
    # actual streams, this reduces to: scaled_t = frame_index * (base_fps / fps).
    # Note: fps == base_fps reproduces the integer path bit-for-bit.
    use_cached_temporal_freqs = fps is None
    if fps is not None:
        fps = torch.as_tensor(fps, device=x.device, dtype=torch.float64).reshape(-1)
        if fps.numel() == 1:
            fps = fps.expand(x.shape[0])
        if fps.numel() != x.shape[0]:
            raise ValueError(
                f'Expected one FPS value per video ({x.shape[0]}), got {fps.numel()}'
            )
        if not bool(torch.isfinite(fps).all()) or not bool((fps > 0).all()):
            raise ValueError('FPS values must be finite and positive')
        use_cached_temporal_freqs = bool((fps == float(base_fps)).all())
        if not use_cached_temporal_freqs:
            positions = torch.arange(
                f, device=x.device, dtype=torch.float64
            ).unsqueeze(0) * (float(base_fps) / fps).unsqueeze(1)
            f_half = dit.freqs[0].shape[-1]
            f_freqs = freqs_cis_at_positions(2 * f_half, positions)
            freqs = torch.cat([
                f_freqs.view(x.shape[0], f, 1, 1, -1).expand(-1, -1, h, w, -1),
                dit.freqs[1][:h].to(x.device).view(1, 1, h, 1, -1).expand(x.shape[0], f, -1, w, -1),
                dit.freqs[2][:w].to(x.device).view(1, 1, 1, w, -1).expand(x.shape[0], f, h, -1, -1),
            ], dim=-1).reshape(x.shape[0], f * h * w, 1, -1)
    if use_cached_temporal_freqs:
        f_freqs = dit.freqs[0][:f]

        freqs = torch.cat([
            f_freqs.view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    output = {
        "x": x,
        "t": t,
        "t_mod": t_mod,
        "context": context,
        "context_mask": context_mask,
        "freqs": freqs,
        "grid_size": grid_size,
        "tokens_per_frame": tokens_per_frame,
        "batch_size": latents.shape[0],
    }
    return output


# ***************************
# action-dit pre

def mot_pre_action_dit(
    dit,
    action_tokens,
    timestep,
    context,
    context_mask,
    fps=None,
    base_fps=30.0,
    rope_mode='legacy',
    video_freqs=None,
    physical_base_fps=16.0,
    temporal_compression_factor=4.0,
    start_frame_offset=1.0,
    action_domain=None,
    co_latent_tokens=None,
    co_latent_fps=None,
    # Paired latent rows follow frame_ids[1:] (transition to the next frame), the
    # LoadEgoRootLatent convention the latent stream trains with: offset 1.
    co_latent_start_frame_offset=1.0,
    ):

    if co_latent_tokens is not None:
        return _mot_pre_action_dit_co(
            dit, action_tokens, co_latent_tokens, timestep, context, context_mask,
            fps=fps, base_fps=base_fps, rope_mode=rope_mode, video_freqs=video_freqs,
            physical_base_fps=physical_base_fps, temporal_compression_factor=temporal_compression_factor,
            start_frame_offset=start_frame_offset, action_domain=action_domain,
            co_latent_fps=co_latent_fps, co_latent_start_frame_offset=co_latent_start_frame_offset)

    seq_len = action_tokens.shape[1]
    if rope_mode not in ('physical', 'legacy'):
        raise ValueError(f'Unknown action RoPE mode: {rope_mode!r}')
    if rope_mode == 'legacy' and seq_len > dit.freqs.shape[0]:
        raise ValueError(
            f"Action token length {seq_len} exceeds RoPE cache {dit.freqs.shape[0]}."
        )

    with torch.amp.autocast('cuda', dtype=torch.float32):
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    t = t.to(dtype=action_tokens.dtype)
    t_mod = t_mod.to(dtype=action_tokens.dtype)
    timestep = timestep.to(dtype=action_tokens.dtype)

    action_domain = normalize_action_domain(
        action_domain, getattr(dit, 'default_action_domain', 'real'), action_tokens.shape[0])
    if getattr(dit, 'ffn_mode', 'single') == 'dual':
        tokens = dit.encode_action(action_tokens, action_domain)
    else:
        tokens = dit.action_encoder(action_tokens)

    context = dit.text_embedding(context)

    use_cached_action_freqs = rope_mode == 'legacy' and fps is None
    if rope_mode == 'physical':
        if fps is None:
            raise ValueError('physical action RoPE requires action FPS')
        freqs = build_action_physical_rope(
            fps, batch_size=tokens.shape[0], seq_len=seq_len,
            video_freqs=video_freqs, action_head_dim=2 * dit.freqs.shape[-1],
            device=tokens.device, base_fps=physical_base_fps,
            temporal_compression_factor=temporal_compression_factor,
            start_frame_offset=start_frame_offset,
        )
    elif fps is not None:
        fps = torch.as_tensor(fps, device=tokens.device, dtype=torch.float64).reshape(-1)
        if fps.numel() == 1:
            fps = fps.expand(tokens.shape[0])
        if fps.numel() != tokens.shape[0]:
            raise ValueError(
                f'Expected one action FPS value per batch item ({tokens.shape[0]}), '
                f'got {fps.numel()}'
            )
        if not bool(torch.isfinite(fps).all()) or not bool((fps > 0).all()):
            raise ValueError('Action FPS values must be finite and positive')
        use_cached_action_freqs = bool((fps == float(base_fps)).all())
        if not use_cached_action_freqs:
            positions = torch.arange(
                seq_len, device=tokens.device, dtype=torch.float64
            ).unsqueeze(0) * (float(base_fps) / fps).unsqueeze(1)
            f_half = dit.freqs.shape[-1]
            f_freqs = freqs_cis_at_positions(2 * f_half, positions)
            freqs = f_freqs.view(tokens.shape[0], seq_len, 1, -1)
    if use_cached_action_freqs:
        freqs = dit.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)

    output = {
        "tokens": tokens,
        "t": t,
        "t_mod": t_mod,
        "context": context,
        "context_mask": context_mask,
        "freqs": freqs,
        "seq_len": seq_len,
        "batch_size": tokens.shape[0],
        "action_domain": action_domain,
    }
    return output


def _mot_pre_action_dit_co(
    dit, uas_tokens, latent_tokens, timestep, context, context_mask, *,
    fps, base_fps, rope_mode, video_freqs, physical_base_fps, temporal_compression_factor,
    start_frame_offset, action_domain, co_latent_fps, co_latent_start_frame_offset,
):
    """Co-denoise: [UAS tokens | latent tokens] in one action sequence, one shared timestep.

    Each segment is encoded by its own adapter and gets RoPE from its own clock (UAS at the
    action FPS, latent at the latent FPS); FFNs and heads are routed by CoDenoiseDomain.
    """
    if getattr(dit, 'ffn_mode', 'single') != 'dual':
        raise ValueError('co-denoise requires the dual-FFN action DiT')
    domain = normalize_action_domain(action_domain, getattr(dit, 'default_action_domain', 'real'),
                                     uas_tokens.shape[0])
    if domain != 'real':
        raise ValueError('co-denoise pairs latent tokens with real (UAS) action batches only')
    if latent_tokens.shape[0] != uas_tokens.shape[0]:
        raise ValueError('co-denoise latent and UAS batch sizes differ')
    offset = 1.0 if co_latent_start_frame_offset is None else co_latent_start_frame_offset
    common = dict(base_fps=base_fps, rope_mode=rope_mode, video_freqs=video_freqs,
                  physical_base_fps=physical_base_fps,
                  temporal_compression_factor=temporal_compression_factor)
    uas = mot_pre_action_dit(dit, uas_tokens, timestep, context, context_mask, fps=fps,
                             start_frame_offset=start_frame_offset, action_domain='real', **common)
    if co_latent_fps is None and rope_mode == 'physical':
        # the latent clock (sampled video fps) differs from the UAS action clock
        raise ValueError('co-denoise with physical RoPE needs co_latent_fps (the paired latent clock)')
    lat_fps = fps if co_latent_fps is None else co_latent_fps
    lat_freqs = mot_pre_action_dit(dit, latent_tokens, timestep, context, context_mask, fps=lat_fps,
                                   start_frame_offset=offset, action_domain='latent', **common)
    batch = uas_tokens.shape[0]

    def batched(freqs, length):
        return freqs if freqs.dim() == 4 else freqs.unsqueeze(0).expand(batch, length, -1, -1)

    uas['tokens'] = torch.cat([uas['tokens'], lat_freqs['tokens']], dim=1)
    uas['freqs'] = torch.cat([batched(uas['freqs'], uas['seq_len']),
                              batched(lat_freqs['freqs'], lat_freqs['seq_len'])], dim=1)
    uas['action_domain'] = CoDenoiseDomain(uas['seq_len'])
    uas['co_latent_len'] = lat_freqs['seq_len']
    uas['seq_len'] = uas['seq_len'] + lat_freqs['seq_len']
    return uas


# ***************************
# video-dit post

def mot_post_video_dit(dit, video_tokens, video_pre):
    x = video_tokens
    x = dit.head(x, video_pre['t'])
    x = dit.unpatchify(x, video_pre['grid_size'])
    return x


# ***************************
# action-dit post
def mot_post_action_dit(dit, action_tokens, action_pre):
    if getattr(dit, 'ffn_mode', 'single') == 'dual':
        return dit.decode_action(action_tokens, action_pre['action_domain'])
    return dit.head(action_tokens)


# ***************************
# mot_blocks forward


def forward_one_layer(
    *,
    layer_idx,
    dit_d,
    available_dits,
    tokens_all,
    freqs_d,
    t_mod_d,
    attention_mask_d,
    context_d,
    embed_d,
    video_seq_len,
    input_kv_cache,
    return_kv_cache,
    kv_cache,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    gradient_checkpointing_level,
    attn_method,
    action_domain=None,
): 

    assert gradient_checkpointing_level in ['block', 'op']

    block_level_grad_ckpt = gradient_checkpointing_level == 'block'

    if use_gradient_checkpointing_offload and block_level_grad_ckpt:
        with torch.autograd.graph.save_on_cpu():
            return torch.utils.checkpoint.checkpoint(
                _forward_one_layer,
                layer_idx=layer_idx,
                dit_d=dit_d,
                available_dits=available_dits,
                tokens_all=tokens_all,
                freqs_d=freqs_d,
                t_mod_d=t_mod_d,
                attention_mask_d=attention_mask_d,
                context_d=context_d,
                embed_d=embed_d,
                video_seq_len=video_seq_len,
                input_kv_cache=input_kv_cache,
                return_kv_cache=return_kv_cache,
                kv_cache=kv_cache,
                use_gradient_checkpointing=False,
                use_gradient_checkpointing_offload=False,
                attn_method=attn_method,
                action_domain=action_domain,
                use_reentrant=False,
            )
    elif use_gradient_checkpointing and block_level_grad_ckpt:
        return torch.utils.checkpoint.checkpoint(
            _forward_one_layer,
            layer_idx=layer_idx,
            dit_d=dit_d,
            available_dits=available_dits,
            tokens_all=tokens_all,
            freqs_d=freqs_d,
            t_mod_d=t_mod_d,
            attention_mask_d=attention_mask_d,
            context_d=context_d,
            embed_d=embed_d,
            video_seq_len=video_seq_len,
            input_kv_cache=input_kv_cache,
            return_kv_cache=return_kv_cache,
            kv_cache=kv_cache,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
            attn_method=attn_method,
            action_domain=action_domain,
            use_reentrant=False,
        )

    else:
        # no gradient checkpointing
        # maybe using op-level gradient checkpointing

        return _forward_one_layer(
            layer_idx=layer_idx,
            dit_d=dit_d,
            available_dits=available_dits,
            tokens_all=tokens_all,
            freqs_d=freqs_d,
            t_mod_d=t_mod_d,
            attention_mask_d=attention_mask_d,
            context_d=context_d,
            embed_d=embed_d,
            video_seq_len=video_seq_len,
            input_kv_cache=input_kv_cache,
            return_kv_cache=return_kv_cache,
            kv_cache=kv_cache,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            attn_method=attn_method,
            action_domain=action_domain,
        )

def _forward_one_layer(
    *,
    layer_idx,
    dit_d,
    available_dits,
    tokens_all,
    freqs_d,
    t_mod_d,
    attention_mask_d,
    context_d,
    embed_d,
    video_seq_len,
    input_kv_cache,
    return_kv_cache,
    kv_cache,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    attn_method,
    action_domain=None,
):
    """Forward one DiT layer and return updated states."""
    q_chunks = []
    k_chunks = []
    v_chunks = []
    cached = {}
    gated_delta_outs = []

    block_types = []
    block_names = []

    # split infer to self-atten qkv
    for name in available_dits:
        block = dit_d[name].blocks[layer_idx]
        block_names.append(name)
        block_type = dit_d[name].layers_settings[layer_idx]
        block_types.append(block_type)
        if block_type == "SKIP":
            q_chunks.append(None)
            k_chunks.append(None)
            v_chunks.append(None)
            gated_delta_outs.append(None)
            if return_kv_cache:
                kv_cache[name].append({"k": None, "v": None})
            cached[name] = {
                "skip": True,
                "tokens": block(tokens_all[name]),
            }
            continue

        q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, gated_delta_out, len_t_mod_shape = dit_block_forward_get_qkv(
            dit_block=block,
            tokens=tokens_all[name],
            freqs=freqs_d[name],
            t_mod=t_mod_d[name],
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        q_chunks.append(q)
        k_chunks.append(k)
        v_chunks.append(v)
        gated_delta_outs.append(gated_delta_out)

        if return_kv_cache:
            kv_cache[name].append({"k": k, "v": v})

        cached[name] = {
            "residual_x": residual_x,
            "gate_msa": gate_msa,
            "shift_mlp": shift_mlp,
            "scale_mlp": scale_mlp,
            "gate_mlp": gate_mlp,
            "len_t_mod_shape": len_t_mod_shape,
        }

    atten_out_slices_d = {}

    if "video" in embed_d:
        assert video_seq_len == embed_d["video"].shape[1]

    if "GATED" in block_types or "SKIP" in block_types or len(block_types) == 1:
        # only single dit / split infer
        for block_idx, block_type in enumerate(block_types):
            block_name = block_names[block_idx]
            block = dit_d[block_name].blocks[layer_idx]

            if block_type == "GATED":
                attn_out = gated_delta_outs[block_idx]
            elif block_type == "SKIP":
                atten_out_slices_d[block_name] = cached[block_name]["tokens"]
                continue
            elif block_type in ["FA", "SWA", "DSWA"]:
                if block_name == "video":
                    q = q_chunks[block_idx]
                    k = k_chunks[block_idx]
                    v = v_chunks[block_idx]
                    num_heads = block.self_attn.num_heads

                    if len(input_kv_cache) != 0:
                        curr_kv_cache = input_kv_cache.get("action", None)
                    else:
                        curr_kv_cache = None

                    if curr_kv_cache is not None:
                        if attn_method != "flex":
                            raise NotImplementedError("video_with_action_cache requires flex attention.")
                        action_cache = curr_kv_cache[layer_idx]
                        k_action = action_cache["k"]
                        v_action = action_cache["v"]
                        sub_mask, _ = attention_mask_d[f"video_with_action_cache@{block_type}"]
                        k_cat = torch.cat([k, k_action], dim=1)
                        v_cat = torch.cat([v, v_action], dim=1)
                        attn_out = self_attention_with_mask_wrapper(
                            q=q,
                            k=k_cat,
                            v=v_cat,
                            num_heads=num_heads,
                            ctx_mask=sub_mask,
                            extra_attn_info=dict(window_size=-1),
                            use_gradient_checkpointing=use_gradient_checkpointing,
                            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                            attn_method=attn_method,
                        )
                    else:
                        # video split infer with frame-level mask
                        sub_mask, extra_attn_info = attention_mask_d[f"video_only@{block_type}"]

                        if block_type == "SWA":
                            attn_out = self_attention_swa_wrapper(
                                q=q,
                                k=k,
                                v=v,
                                num_heads=num_heads,
                                ctx_mask=sub_mask,
                                extra_attn_info=extra_attn_info,
                                use_gradient_checkpointing=use_gradient_checkpointing,
                                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                                attn_method=attn_method,
                            )
                        elif block_type == "DSWA":
                            attn_out = self_attention_dswa_wrapper(
                                q=q,
                                k=k,
                                v=v,
                                num_heads=num_heads,
                                ctx_mask=sub_mask,
                                extra_attn_info=extra_attn_info,
                                use_gradient_checkpointing=use_gradient_checkpointing,
                                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                                attn_method=attn_method,
                            )
                        elif block_type == "FA":
                            attn_out = self_attention_fa_wrapper(
                                q=q,
                                k=k,
                                v=v,
                                num_heads=num_heads,
                                ctx_mask=sub_mask,
                                extra_attn_info=extra_attn_info,
                                use_gradient_checkpointing=use_gradient_checkpointing,
                                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                                attn_method=attn_method,
                            )

                else:
                    # action branch
                    if len(input_kv_cache) != 0:
                        curr_kv_cache = input_kv_cache["video"][layer_idx]
                        k_video = curr_kv_cache["k"]
                        v_video = curr_kv_cache["v"]
                    else:
                        k_video = None
                        v_video = None

                    q = q_chunks[block_idx]
                    k = k_chunks[block_idx]
                    v = v_chunks[block_idx]
                    num_heads = block.self_attn.num_heads

                    if k_video is None:
                        # action split infer
                        sub_mask, extra_attn_info = attention_mask_d["action_only@FA"]
                        attn_out = self_attention_fa_wrapper(  # action is FA
                            q=q,
                            k=k,
                            v=v,
                            num_heads=num_heads,
                            ctx_mask=sub_mask,
                            extra_attn_info=extra_attn_info,
                            use_gradient_checkpointing=use_gradient_checkpointing,
                            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                            attn_method=attn_method,
                        )
                        from kairos.commons.trainers.joint_modes.numerical_health import trace_action_attention
                        trace_action_attention(q, k, v, attn_out, layer=layer_idx, num_heads=num_heads)
                    else:
                        # action forward using video cache, action is FA, (SWA is for placeholder)
                        sub_mask, _ = attention_mask_d["action_with_video_cache@SWA"] if 'action_with_video_cache@SWA' in attention_mask_d else attention_mask_d["action_with_video_cache@FA"]
                        k_cat = torch.cat([k_video, k], dim=1)
                        v_cat = torch.cat([v_video, v], dim=1)
                        attn_out = self_attention_fa_wrapper( # action is FA
                            q=q,
                            k=k_cat,
                            v=v_cat,
                            num_heads=num_heads,
                            ctx_mask=sub_mask,
                            extra_attn_info=dict(window_size=-1), # reset window_size while action-with-cache, cause action is FA
                            use_gradient_checkpointing=use_gradient_checkpointing,
                            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                            attn_method=attn_method,
                        )
            else:
                raise ValueError(f"Invalid block type: {block_type}")

            atten_out_slices_d[block_name] = attn_out
    else:
        # mix attention ['video', 'action'] in dit_d

        block_type = dit_d["video"].layers_settings[layer_idx]
        atten_mask, extra_attn_info = attention_mask_d[f"video_action_mixed@{block_type}"]
        # two dit heads are expected to be identical.
        block = dit_d[block_names[0]].blocks[layer_idx]
        num_heads = block.self_attn.num_heads

        mixed_attn_out = self_attention_video_action_mixed_wrapper(
            q_chunks=q_chunks,
            k_chunks=k_chunks,
            v_chunks=v_chunks,
            num_heads=num_heads,
            ctx_mask=atten_mask,
            extra_attn_info=extra_attn_info,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            block_type=block_type,
            attn_method=attn_method,
        )
        video_attn_out = mixed_attn_out[:, :video_seq_len, :]
        action_attn_out = mixed_attn_out[:, video_seq_len:, :]
        atten_out_slices_d["video"] = video_attn_out
        atten_out_slices_d["action"] = action_attn_out

    out_tokens = dict()
    for name in available_dits:
        if cached[name].get("skip", False):
            out_tokens[name] = cached[name]["tokens"]
            continue

        block = dit_d[name].blocks[layer_idx]
        out = dit_block_forward_cross_ffn(
            dit_block=block,
            residual_x=cached[name]["residual_x"],
            gate_msa=cached[name]["gate_msa"],
            shift_mlp=cached[name]["shift_mlp"],
            scale_mlp=cached[name]["scale_mlp"],
            gate_mlp=cached[name]["gate_mlp"],
            len_t_mod_shape=cached[name]["len_t_mod_shape"],
            atten_out=atten_out_slices_d[name],
            context=context_d[name]["context"],
            context_mask=context_d[name]["context_mask"],
            action_domain=action_domain if name == 'action' else None,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        out_tokens[name] = out

    return out_tokens, kv_cache



def mot_dit_blocks_forward(
    dit_d,
    attention_mask_d,
    embed_d,
    freqs_d,
    context_d,
    t_mod_d,
    video_seq_len,
    input_kv_cache=dict(),
    return_kv_cache=False,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    gradient_checkpointing_level='block',
    action_domain=None,
):  
    '''
        support mode: 
            1. video_cache_forward
            2. action_forward_with_video_cache
            3. video_forward
            4. video_action_joint_forward
    '''
    # dit ['video', 'action', video&action']


    # ***********************************
    # check input mode
    assert 'video' in dit_d or 'action' in dit_d
    if len(input_kv_cache) > 0:
        assert len(input_kv_cache) == 1
        cache_name = next(iter(input_kv_cache.keys()))
        if cache_name == 'video':
            # action_forward_with_video_cache mode
            assert 'video' not in dit_d
            assert 'action' in dit_d and len(dit_d) == 1
        elif cache_name == 'action':
            # video_forward_with_action_cache mode
            assert 'action' not in dit_d
            assert 'video' in dit_d and len(dit_d) == 1
        else:
            raise ValueError(f"Unsupported input_kv_cache key: {cache_name}")
        assert return_kv_cache == False
    if return_kv_cache:
        assert len(input_kv_cache) == 0

    if 'video' in dit_d:
        available_dits = ['video']
    else:
        available_dits = []
    for key in dit_d:
        if key not in available_dits:
            available_dits.append(key)

    # chech input mode
    # ***********************************

    _attn_methods = [dit_d[key].attn_method for key in dit_d]
    assert len(set(_attn_methods)) == 1, 'all dit should have the same attn_methods'
    attn_method = _attn_methods[0]

    num_layers_list  = [dit.num_layers for dit in dit_d.values()]
    assert len(set(num_layers_list)) == 1, 'all dit should have the same number of layers'
    num_layers = num_layers_list[0]

    tokens_all = {k: v for k, v in embed_d.items()}

    kv_cache = defaultdict(list)

    for layer_idx in range(num_layers):
        tokens_all, kv_cache = forward_one_layer(
            layer_idx=layer_idx,
            dit_d=dit_d,
            available_dits=available_dits,
            tokens_all=tokens_all,
            freqs_d=freqs_d,
            t_mod_d=t_mod_d,
            attention_mask_d=attention_mask_d,
            context_d=context_d,
            embed_d=embed_d,
            video_seq_len=video_seq_len,
            input_kv_cache=input_kv_cache,
            return_kv_cache=return_kv_cache,
            kv_cache=kv_cache,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            gradient_checkpointing_level=gradient_checkpointing_level,
            attn_method=attn_method,
            action_domain=action_domain,
        )

    if return_kv_cache:
        for key in kv_cache:
            assert len(kv_cache[key]) == num_layers
        tokens_all['kv_cache'] = kv_cache
        
    return tokens_all



def mot_infer_pure_video_dit_once(
    video_dit,
    latents,
    first_frame_latents,
    fuse_vae_embedding_in_latents,
    timestep,
    context,
    context_mask,
    attention_mask_d,

    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    gradient_checkpointing_level='block',
    fps=None,
    base_fps=16.0,
):

    # typically use this func in for loop, so gen `attention_mask_d` outside this func

    # video-forward
    video_pre = mot_pre_video_dit(dit=video_dit,
                    first_frame_latents=first_frame_latents,
                    latents=latents, 
                    context=context, 
                    context_mask=context_mask,
                    timestep=timestep,
                    fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                    fps=fps,
                    base_fps=base_fps,
                    )
    video_tokens = video_pre["x"]
    output_d = mot_dit_blocks_forward(
        dit_d = {
            "video" : video_dit,
        },
        attention_mask_d=attention_mask_d,
        embed_d={
            "video": video_tokens,
        },
        freqs_d={
            "video": video_pre["freqs"],
        },
        context_d={
            "video": {
                'context': video_pre["context"],
                'context_mask' : video_pre["context_mask"],
            },
        },
        t_mod_d={
            "video": video_pre["t_mod"],
        },
        video_seq_len=video_tokens.shape[1],
        return_kv_cache=False,

        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        gradient_checkpointing_level=gradient_checkpointing_level,
    )
    video_tokens = output_d['video']
    pred_video = mot_post_video_dit(video_dit,video_tokens, video_pre)
    return pred_video


def mot_infer_pure_action_dit_once_with_video_cache(
    action_dit,
    latents_action,
    timestep_action,
    context,
    context_mask,
    attention_mask_d,
    video_kv_cache,
    video_seq_len,
    *,
    fps=None,
    base_fps=30.0,
    rope_mode='legacy',
    video_freqs=None,
    physical_base_fps=16.0,
    temporal_compression_factor=4.0,
    start_frame_offset=1.0,
    action_domain=None,
    co_latent_tokens=None,
    co_latent_fps=None,
):
    # typically use this func in for loop, so gen `attention_mask_d` outside this func

    action_pre = mot_pre_action_dit(
        dit=action_dit,
        action_tokens=latents_action,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
        fps=fps,
        base_fps=base_fps,
        rope_mode=rope_mode,
        video_freqs=video_freqs,
        physical_base_fps=physical_base_fps,
        temporal_compression_factor=temporal_compression_factor,
        start_frame_offset=start_frame_offset,
        action_domain=action_domain,
        co_latent_tokens=co_latent_tokens,
        co_latent_fps=co_latent_fps,
    )
    action_dit_out = mot_dit_blocks_forward(
        dit_d = {
            "action" : action_dit,
        },
        attention_mask_d=attention_mask_d,
        embed_d={
            "action": action_pre['tokens'],
        },
        freqs_d={
            "action": action_pre["freqs"],
        },
        context_d={
            "action": {
                'context': action_pre["context"],
                'context_mask' : action_pre["context_mask"],
            },
        },
        t_mod_d={
            "action": action_pre["t_mod"],
        },
        video_seq_len=video_seq_len,
        input_kv_cache={
            'video' : video_kv_cache,
        },
        return_kv_cache=False,
        action_domain=action_pre['action_domain'],
    )
    action_tokens = action_dit_out['action']
    pred_action = mot_post_action_dit(action_dit, action_tokens, action_pre)
    return pred_action


def mot_infer_pure_action_dit_cache_once(
    action_dit,
    action_latents,
    timestep_action,
    context,
    context_mask,
    attention_mask_d,
    *,
    fps=None,
    base_fps=30.0,
    rope_mode='legacy',
    video_freqs=None,
    physical_base_fps=16.0,
    temporal_compression_factor=4.0,
    start_frame_offset=1.0,
    action_domain=None,
):
    action_pre = mot_pre_action_dit(
        dit=action_dit,
        action_tokens=action_latents,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
        fps=fps,
        base_fps=base_fps,
        rope_mode=rope_mode,
        video_freqs=video_freqs,
        physical_base_fps=physical_base_fps,
        temporal_compression_factor=temporal_compression_factor,
        start_frame_offset=start_frame_offset,
        action_domain=action_domain,
    )
    action_out = mot_dit_blocks_forward(
        dit_d={
            "action": action_dit,
        },
        attention_mask_d=attention_mask_d,
        embed_d={
            "action": action_pre["tokens"],
        },
        freqs_d={
            "action": action_pre["freqs"],
        },
        context_d={
            "action": {
                "context": action_pre["context"],
                "context_mask": action_pre["context_mask"],
            },
        },
        t_mod_d={
            "action": action_pre["t_mod"],
        },
        video_seq_len=0,
        return_kv_cache=True,
        action_domain=action_pre['action_domain'],
    )
    return action_out["kv_cache"]["action"]


def mot_infer_pure_video_dit_once_with_action_cache(
    video_dit,
    latents,
    first_frame_latents,
    fuse_vae_embedding_in_latents,
    timestep,
    context,
    context_mask,
    attention_mask_d,
    action_kv_cache,

    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    gradient_checkpointing_level='block',
    fps=None,
    base_fps=16.0,
):
    video_pre = mot_pre_video_dit(
        dit=video_dit,
        first_frame_latents=first_frame_latents,
        latents=latents,
        context=context,
        context_mask=context_mask,
        timestep=timestep,
        fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        fps=fps,
        base_fps=base_fps,
    )
    video_tokens = video_pre["x"]
    output_d = mot_dit_blocks_forward(
        dit_d={
            "video": video_dit,
        },
        attention_mask_d=attention_mask_d,
        embed_d={
            "video": video_tokens,
        },
        freqs_d={
            "video": video_pre["freqs"],
        },
        context_d={
            "video": {
                "context": video_pre["context"],
                "context_mask": video_pre["context_mask"],
            },
        },
        t_mod_d={
            "video": video_pre["t_mod"],
        },
        video_seq_len=video_tokens.shape[1],
        input_kv_cache={
            "action": action_kv_cache,
        },
        return_kv_cache=False,

        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        gradient_checkpointing_level=gradient_checkpointing_level,
    )
    video_tokens = output_d["video"]
    pred_video = mot_post_video_dit(video_dit, video_tokens, video_pre)
    return pred_video


def mot_infer_joint_video_action_dit_once(
    video_dit,
    action_dit,

    # *************************************************
    # shared inputs
    context: torch.Tensor = None,
    context_mask: torch.Tensor = None,
    attention_mask_d: dict = None,

    # *************************************************
    # video inputs
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,

    fuse_vae_embedding_in_latents: bool = False,
    first_frame_latents: Optional[torch.Tensor] = None,

    # *************************************************
    # action inputs
    action_latents: Optional[torch.Tensor] = None,
    timestep_action: Optional[torch.Tensor] = None,

    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    gradient_checkpointing_level='block',
    fps=None,
    base_fps=16.0,
    action_fps=None,
    action_base_fps=30.0,
    action_rope_mode='physical',
    video_temporal_compression_factor=4.0,
    action_start_frame_offset=1.0,
    action_domain=None,
    co_latent_tokens=None,
    co_latent_fps=None,
):

    # typically use this func in for loop, so gen `attention_mask_d` outside this func
    # Calls without either FPS retain the pre-FPS legacy interface. Explicit
    # physical training must supply BOTH rates; never silently align only one.
    aligned_action = action_rope_mode == 'physical' and (fps is not None or action_fps is not None)
    if aligned_action:
        if fps is None or action_fps is None:
            raise ValueError('physical joint RoPE requires both video FPS and action FPS')
        if video_dit.patch_size[0] != 1:
            raise ValueError('physical joint RoPE requires temporal patch size 1')
        if float(video_temporal_compression_factor) != 4.0:
            raise ValueError('this Wan VAE path requires temporal_compression_factor=4')
    if action_rope_mode not in ('physical', 'legacy'):
        raise ValueError(f'Unknown action RoPE mode: {action_rope_mode!r}')

    video_pre = mot_pre_video_dit(dit=video_dit,
                    first_frame_latents=first_frame_latents,
                    latents=latents, 
                    context=context, 
                    context_mask=context_mask,
                    timestep=timestep,
                    fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                    fps=fps,
                    base_fps=base_fps,
                    )

    action_pre = mot_pre_action_dit(
        dit=action_dit,
        action_tokens=action_latents,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
        fps=action_fps,
        base_fps=action_base_fps,
        rope_mode='physical' if aligned_action else 'legacy',
        video_freqs=video_dit.freqs,
        physical_base_fps=base_fps,
        temporal_compression_factor=video_temporal_compression_factor,
        start_frame_offset=action_start_frame_offset,
        action_domain=action_domain,
        co_latent_tokens=co_latent_tokens,
        co_latent_fps=co_latent_fps,
    )

    video_tokens = video_pre["x"]
    action_tokens = action_pre["tokens"]

    tokens_out = mot_dit_blocks_forward(
        dit_d = {
            "video" : video_dit,
            "action" : action_dit,
        },
        attention_mask_d=attention_mask_d,
        embed_d={
            "video": video_tokens,
            "action": action_tokens,
        },
        freqs_d={
            "video": video_pre["freqs"],
            "action": action_pre["freqs"],
        },
        context_d={
            "video": {
                'context': video_pre["context"],
                'context_mask': video_pre["context_mask"],
            },
            "action": {
                'context': action_pre["context"],
                'context_mask': action_pre["context_mask"],
            },
        },
        t_mod_d={
            "video": video_pre["t_mod"],
            "action": action_pre["t_mod"],
        },
        video_seq_len=video_tokens.shape[1],

        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        gradient_checkpointing_level=gradient_checkpointing_level,
        action_domain=action_pre['action_domain'],
    ) 

    pred_video = mot_post_video_dit(video_dit,tokens_out["video"], video_pre)

    pred_action = mot_post_action_dit(action_dit,tokens_out["action"], action_pre)

    return pred_video, pred_action
