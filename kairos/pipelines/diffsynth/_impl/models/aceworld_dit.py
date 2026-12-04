from functools import lru_cache
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from transformers.activations import ACT2CLS
# from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNorm
# from apex.normalization.fused_layer_norm import FusedRMSNorm
from kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm import FusedRMSNorm
from kairos.pipelines.diffsynth._impl.fla_local.layers.unbalanceLinear import UnbalanceTPLinearFullWeight, int_list_to_sum_list
from .utils import hash_state_dict_keys
from .wan_video_camera_controller import SimpleAdapter
try:
    import flash_attn_interface
    # FLASH_ATTN_3_AVAILABLE = True
    # NOTE: forcing disable flash_attn3 for a800
    FLASH_ATTN_3_AVAILABLE = False
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False

# try:
#     # from fla.layers import GatedDeltaNet
# except ModuleNotFoundError:
#     pass

@lru_cache(1)
def logging_once(msg):
    print(msg)

from kairos.pipelines.diffsynth._impl.fla_local.layers import GatedDeltaNet
from kairos.pipelines.diffsynth._impl.fla_local.layers.gated_deltanet_with_tp import GatedDeltaNet as GatedDeltaNetWithTP
from kairos.pipelines.diffsynth._impl.fla_local.models.utils import Cache as fla_Cahce

logging_once('using GatedDeltaNet from fla_local')

import torch.distributed as dist
import gc
import time
import pickle
from megatron.core import parallel_state
# ***************************************
# debug code
# import os
# DEBUG_CLOSE_FLASH_ATTN = int(os.environ.get('DEBUG_CLOSE_FLASH_ATTN','0')) == 1
# print('DEBUG_CLOSE_FLASH_ATTN: {}'.format(DEBUG_CLOSE_FLASH_ATTN))
# debug code
# ***************************************

def cacher_hook(module, grad_input, grad_output):
    # called after all gradients of this module are computed
    torch.cuda.empty_cache()

def int_list_to_sum_list(int_list):
    """
    Turn a list of integers into its list of cumulative sums.
    """
    # empty input -> empty output
    if not isinstance(int_list, list) or not all(isinstance(x, int) for x in int_list):
        raise ValueError("input must be a list of integers")
    
    sum_list = []
    current_sum = 0  # running sum
    
    for num in int_list:
        current_sum += num
        sum_list.append(current_sum)
    
    return sum_list

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, 
                    compatibility_mode=False, attn_mask=None, window_size=(-1, -1), return_attn_probs=False):
    
    # ***************************************
    # debug code
    # if DEBUG_CLOSE_FLASH_ATTN:
    #     compatibility_mode = True
    # debug code
    # ***************************************
    if compatibility_mode or attn_mask is not None:
        q = rearrange(q, "b s n d -> b n s d")
        k = rearrange(k, "b s n d -> b n s d")
        v = rearrange(v, "b s n d -> b n s d")
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = rearrange(x, "b n s d -> b s n d")
    elif FLASH_ATTN_3_AVAILABLE:
        x = flash_attn_interface.flash_attn_func(
            q, k, v, window_size=window_size,
            return_attn_probs=return_attn_probs
        )
        if return_attn_probs:
            x, probs = x[0], x[1]
            return x, probs
    elif FLASH_ATTN_2_AVAILABLE:
        x = flash_attn.flash_attn_func(
            q, k, v, window_size=window_size,
            return_attn_probs=return_attn_probs
        )
        if return_attn_probs:
            x, probs = x[0], x[1]
            return x, probs
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s n d -> b n s d")
        k = rearrange(k, "b s n d -> b n s d")
        v = rearrange(v, "b s n d -> b n s d")
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s n d")
    else:
        raise RuntimeError("do not use pytorch attention")
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)

def rope_apply_for3d(x, num_frames, freqs, num_heads):
    B, L, D = x.shape
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)

    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)

    x_out = x_out.reshape(B, L, D)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        
    def forward(self, q, k, v, attn_mask=None, window_size=(-1, -1)):
        q = rearrange(q, "b s (n d) -> b s n d", n=self.num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=self.num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=self.num_heads)
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, attn_mask=attn_mask, window_size=window_size)
        x = rearrange(x, "b s n d -> b s (n d)", n=self.num_heads)
        return x
def _distribute_input_unbalance_tp(x, context_group, chunk_list):
    """Scatter the input across GPUs."""

    context_group_world_size = dist.get_world_size(group=context_group)
    context_group_rank = dist.get_rank(group=context_group)
    if context_group_world_size <= 1:
        return x

    if context_group_world_size != len(chunk_list):
        raise RuntimeError("uneven TP split: context_group_world_size does not match chunk_list")
    
    B, N, D = x.shape

    chunk_sum_list = int_list_to_sum_list(chunk_list)    
    chunk_sum_list.insert(0,0)
    shard_dim = D // chunk_sum_list[-1]
    if shard_dim != D / chunk_sum_list[-1]:
        raise RuntimeError("uneven TP gather: chunk_list does not match the input tensor size")

    start_idx = shard_dim * chunk_sum_list[context_group_rank]
    end_idx = shard_dim * chunk_sum_list[context_group_rank + 1]
    
    local_x = x[:, :, start_idx:end_idx].contiguous()
    
    return local_x

def _gather_input_unbalance_tp(x, context_group, chunk_list):

    context_group_world_size = dist.get_world_size(group=context_group)
    context_group_rank = dist.get_rank(group=context_group)

    if context_group_world_size <= 1:
        return x
    if context_group_world_size != len(chunk_list):
        raise RuntimeError("uneven TP gather: context_group_world_size does not match chunk_list")

    B, N, D_local = x.shape
    
    chunk_sum_list = int_list_to_sum_list(chunk_list)    
    chunk_sum_list.insert(0,0)
    shard_dim = D_local // chunk_list[context_group_rank]
    if shard_dim != D_local / chunk_list[context_group_rank]:
        raise RuntimeError("uneven TP gather: chunk_list does not match the input tensor size")

    total_dim = chunk_sum_list[-1] * shard_dim

    start_idx = shard_dim * chunk_sum_list[context_group_rank]
    end_idx = shard_dim * chunk_sum_list[context_group_rank + 1]

    full_output = torch.zeros(B, N , total_dim,
                                device=x.device,
                                dtype=x.dtype)
    full_output[:, :, start_idx:end_idx] = x

    dist.all_reduce(full_output, op=dist.ReduceOp.SUM, group=context_group)

    return full_output


class _GatherForwardSplitBackward_UnbalanceTP(torch.autograd.Function):
    """Gather the input from model parallel region and concatenate.

    Args:
        input_: input matrix.
        process_group: parallel mode.
        dim: dimension
    """

    @staticmethod
    def forward(ctx, input_, group, chunk_list):
        ctx.context_group = group
        ctx.chunk_list = chunk_list
        return _gather_input_unbalance_tp(input_, group, chunk_list)

    @staticmethod
    def backward(ctx, grad_output):
        # TP do not need to scale the grad_output
        return _distribute_input_unbalance_tp(grad_output, ctx.context_group, ctx.chunk_list), None, None


class _SplitForwardGatherBackward_UnbalanceTP(torch.autograd.Function):
    """
    Split the input and keep only the corresponding chuck to the rank.

    Args:
        input_: input matrix.
        process_group: parallel mode.
        dim: dimension
    """

    @staticmethod
    def forward(ctx, input_, group, chunk_list):
        ctx.context_group = group
        ctx.chunk_list = chunk_list
        return _distribute_input_unbalance_tp(input_, group, chunk_list)

    @staticmethod
    def backward(ctx, grad_output):
        # TP do not need to scale the grad_output
        return _gather_input_unbalance_tp(grad_output, ctx.context_group, ctx.chunk_list), None, None

def split_forward_gather_backward_unbalance_tp(input_, group, chunk_list):
    return _SplitForwardGatherBackward_UnbalanceTP.apply(input_, group, chunk_list)


def gather_forward_split_backward_unbalance_tp(input_, group, chunk_list):
    return _GatherForwardSplitBackward_UnbalanceTP.apply(input_, group, chunk_list)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, dilated_length=1, window_size=3, attend_k0=False, attend_k0_with_module=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dilated_length = dilated_length
        self.window_size = window_size
        self.attend_k0 = attend_k0

        self.attend_k0_with_module = attend_k0_with_module
        if self.attend_k0_with_module:
            self.k_k0 = nn.Linear(dim, dim)
            self.v_k0 = nn.Linear(dim, dim)
            self.norm_k0 = FusedRMSNorm(dim, eps=eps)

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = FusedRMSNorm(dim, eps=eps)
        self.norm_k = FusedRMSNorm(dim, eps=eps)
        
        self.attn = AttentionModule(self.num_heads)
    
    def extra_repr(self):
        return f'dilated_length={self.dilated_length}, window_size={self.window_size}'
    
    def forward(self, x, f, freqs, L=1):
        dilated_length = self.dilated_length

        l_q = self.q(x)
        l_k = self.k(x)

        q = self.norm_q(l_q)
        k = self.norm_k(l_k)

        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        # print(f"[{torch.distributed.get_rank()}] q pre:", q.shape)
        use_dilated = dilated_length > 1 and x.shape[1] // (dilated_length * L) > 1


        if self.attend_k0_with_module:
            x0 = x[:,:L]
            fk = self.norm_k0(self.k_k0(x0))
            fv = self.v_k0(x0)
        elif self.attend_k0:
            fk = k[:, :L]
            fv = v[:, :L]

        if use_dilated:
            assert x.shape[1] % L == 0, "L should equal to the num of tokens per frame"
            pad_len = dilated_length * L - x.shape[1] % (dilated_length * L)
            if pad_len != 0:
                q = F.pad(q, (0, 0, 0, pad_len))
                k = F.pad(k, (0, 0, 0, pad_len))
                v = F.pad(v, (0, 0, 0, pad_len))
            # [b (n l) c] -> [(b l) n c]
            q = rearrange(q, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            k = rearrange(k, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            v = rearrange(v, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)

            if self.attend_k0:
                fk = fk.unsqueeze(1).expand(-1, dilated_length, -1, -1).flatten(0, 1)
                fv = fv.unsqueeze(1).expand(-1, dilated_length, -1, -1).flatten(0, 1)

        if not self.attend_k0:
            x = self.attn(q, k, v, window_size=(L*self.window_size, L*self.window_size))
        else:
            q = rearrange(q, "b s (n d) -> b s n d", n=self.num_heads)
            k = rearrange(k, "b s (n d) -> b s n d", n=self.num_heads)
            v = rearrange(v, "b s (n d) -> b s n d", n=self.num_heads)
            x, probs = flash_attention(
                q=q, k=k, v=v, num_heads=self.num_heads, 
                window_size=(L*self.window_size, L*self.window_size), return_attn_probs=True
            )

            fk = rearrange(fk, "b s (n d) -> b s n d", n=self.num_heads)
            fv = rearrange(fv, "b s (n d) -> b s n d", n=self.num_heads)
            x_k0, probs_k0 = flash_attention(
                q=q, k=fk, v=fv, num_heads=self.num_heads, return_attn_probs=True
            )
            probs = probs.transpose(1, 2)
            probs_k0 = probs_k0.transpose(1, 2)
            lse_total = torch.logaddexp(probs, probs_k0)
            w = torch.exp(probs - lse_total).to(x.dtype).unsqueeze(-1)
            w_k0 = torch.exp(probs_k0 - lse_total).to(x.dtype).unsqueeze(-1)
            x = x * w + x_k0 * w_k0
            x = rearrange(x, "b s n d -> b s (n d)", n=self.num_heads)

        out = self.o(x)
        if use_dilated:
            # print(f"[{torch.distributed.get_rank()}] o:", out.shape)
            out = rearrange(out, "(b d) (n l) c -> b (n d l) c", l=L, d=dilated_length)
            # if ignored_len != 0:
            #     out = F.pad(out, (0, 0, 0, ignored_len))
            if pad_len != 0:
                out = out[:, :-pad_len]
        return out


class TPLinearFullWeight(nn.Module):
    def __init__(self, in_dim, out_dim, tp_group = None):
        super().__init__()

        self.current_device = torch.cuda.current_device()

        self.tp_group = tp_group
        self.tp_rank = dist.get_rank(tp_group)
        self.tp_size = dist.get_world_size(tp_group)
        assert out_dim % self.tp_size == 0
        self.shard = out_dim // self.tp_size
        
        full = torch.empty(out_dim, in_dim, device=None, dtype=None)
        nn.init.kaiming_uniform_(full, a=math.sqrt(5))

        full_t = full.to(device=self.current_device) # default dtype=torch.float32

        # no need to broadcast if all rand seeds are aligned
        dist.broadcast(full_t, src=0)
        full = full_t.cpu()
        # only keep shard as parameter
        self.weight = nn.Parameter(full)

        # --- bias initialization ---
        full_b = torch.empty(out_dim)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(full_b, -bound, bound)
        full_b_t = full_b.to(device=self.current_device)
        dist.broadcast(full_b_t, src=0)
        full_b = full_b_t.cpu()
        self.bias = nn.Parameter(full_b)

        def backward_hook(grad):
            if grad is None:
                return None
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=self.tp_group)
            
            # grad_fp32 = grad.to(torch.float32)
            # dist.all_reduce(grad_fp32, op=dist.ReduceOp.SUM, group=self.tp_group)
            # grad = grad_fp32.to(grad.dtype)
            return grad
        
        self.weight.register_hook(backward_hook)
        self.bias.register_hook(backward_hook)

    def forward(self, x):
        start = self.tp_rank * self.shard
        end = start + self.shard

        w_shard = self.weight[start:end]
        b_shard = self.bias[start:end]
        
        # return F.linear(x, w_shard, b_shard)
        return _ColumnParallelElement.apply(x, w_shard, b_shard, self.tp_group)
    
class _ColumnParallelElement(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, tp_group):
        ctx.save_for_backward(input, weight)
        ctx.tp_group = tp_group
        ctx.use_bias = bias is not None

        output = F.linear(input, weight, bias)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight = ctx.saved_tensors
        tp_group = ctx.tp_group

        # 1. grad_input first
        grad_input = grad_output.matmul(weight)
        # 2. start the asynchronous all_reduce (keep the handle)
        handle = dist.all_reduce(grad_input, op=dist.ReduceOp.SUM, group=tp_group, async_op=True)

        # 3. compute grad_weight while communicating (it does not depend on grad_input)
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        input_2d = input.reshape(-1, input.shape[-1])
        grad_weight = grad_output_2d.t().matmul(input_2d)

        grad_bias = None
        if ctx.use_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_output_2d.sum(dim=0)
        # 4. wait for the communication
        handle.wait()


        return grad_input, grad_weight, grad_bias, None

class GradRecorder:
    def __init__(self, name, rank, save_dir):
        self.rank = rank
        self.name = name
        self.save_dir = save_dir
        self.buffer = {}

    def hook(self, tensor_name, slice_meta={"is_sharded": False},):
        def _hook(g):
            if g is None:
                return None
            self.buffer[tensor_name] = {
                "tensor": g.detach().cpu(),
                "slice_meta": slice_meta,
            }
            return None
        return _hook

    def flush(self):
        path = (
            f"{self.save_dir}/rank{self.rank}_{self.name}.pt"
        )
        import os
        os.makedirs(self.save_dir, exist_ok=True)
        torch.save(self.buffer, path)
        print(f"tensor saved: {path}")
        self.buffer.clear()

class SelfAttentionUnbalanceTP(nn.Module):
    def __init__(self, dim: int, num_heads: int, chunk_list: list, eps: float = 1e-6, dilated_length=1, window_size=3, attend_k0=False, attend_k0_with_module=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.chunk_list = chunk_list
        self.chunk_sum_list = int_list_to_sum_list(chunk_list)
        self.chunk_sum_list.insert(0,0)

        self.tp_group = parallel_state.get_context_parallel_group()
        self.tp_size = parallel_state.get_context_parallel_world_size()
        self.tp_rank = dist.get_rank(self.tp_group)
    
        self.num_heads_local = self.chunk_list[self.tp_rank]
        self.head_dim = dim // self.chunk_sum_list[-1] * self.num_heads_local

        self.dilated_length = dilated_length
        self.window_size = window_size
        self.attend_k0 = attend_k0

        self.q = UnbalanceTPLinearFullWeight(dim, dim, chunk_list, tp_group=self.tp_group)
        self.k = UnbalanceTPLinearFullWeight(dim, dim, chunk_list, tp_group=self.tp_group)
        self.v = UnbalanceTPLinearFullWeight(dim, dim, chunk_list, tp_group=self.tp_group)
    
        self.o = nn.Linear(dim, dim)

        self.norm_q = FusedRMSNorm(dim, eps=eps)
        self.norm_k = FusedRMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads_local)


    def extra_repr(self):
        return f'dilated_length={self.dilated_length}, window_size={self.window_size}, tp_size={self.tp_size}'

    def forward(self, x, f, freqs, L=1):
        dilated_length = self.dilated_length

        l_q = self.q(x)
        l_k = self.k(x)

        l_q = gather_forward_split_backward_unbalance_tp(l_q, self.tp_group, self.chunk_list)
        l_k = gather_forward_split_backward_unbalance_tp(l_k, self.tp_group, self.chunk_list)

        q = self.norm_q(l_q)
        k = self.norm_k(l_k)

        q = split_forward_gather_backward_unbalance_tp(q, self.tp_group, self.chunk_list)
        k = split_forward_gather_backward_unbalance_tp(k, self.tp_group, self.chunk_list)

        v = self.v(x)
    
        q = rope_apply_for3d(q, f, freqs, self.num_heads_local)
        k = rope_apply_for3d(k, f, freqs, self.num_heads_local)

        use_dilated = dilated_length > 1 and x.shape[1] // (dilated_length * L) > 1
    
        if self.attend_k0:
            fk = k[:, :L]
            fv = v[:, :L]
        if use_dilated:     
            assert x.shape[1] % L == 0, "L should equal to the num of tokens per frame"
            pad_len = dilated_length * L - x.shape[1] % (dilated_length * L)
            if pad_len != 0:
                q = F.pad(q, (0, 0, 0, pad_len))
                k = F.pad(k, (0, 0, 0, pad_len))
                v = F.pad(v, (0, 0, 0, pad_len))
        
            q = rearrange(q, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            k = rearrange(k, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            v = rearrange(v, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)

            if self.attend_k0:
                fk = fk.unsqueeze(1).expand(-1, dilated_length, -1, -1).flatten(0, 1)
                fv = fv.unsqueeze(1).expand(-1, dilated_length, -1, -1).flatten(0, 1)

        if not self.attend_k0:
            x = self.attn(q, k, v, window_size=(L*self.window_size, L*self.window_size))
        else:
            q = rearrange(q, "b s (n d) -> b s n d", n=self.num_heads_local)
            k = rearrange(k, "b s (n d) -> b s n d", n=self.num_heads_local)
            v = rearrange(v, "b s (n d) -> b s n d", n=self.num_heads_local)
            x, probs = flash_attention(
                q=q, k=k, v=v, num_heads=self.num_heads_local, 
                window_size=(L*self.window_size, L*self.window_size), return_attn_probs=True
            )

            fk = rearrange(fk, "b s (n d) -> b s n d", n=self.num_heads_local)
            fv = rearrange(fv, "b s (n d) -> b s n d", n=self.num_heads_local)
            x_k0, probs_k0 = flash_attention(
                q=q, k=fk, v=fv, num_heads=self.num_heads_local, return_attn_probs=True
            )
            probs = probs.transpose(1, 2)
            probs_k0 = probs_k0.transpose(1, 2)
            lse_total = torch.logaddexp(probs, probs_k0)
            w = torch.exp(probs - lse_total).to(x.dtype).unsqueeze(-1)
            w_k0 = torch.exp(probs_k0 - lse_total).to(x.dtype).unsqueeze(-1)
            x = x * w + x_k0 * w_k0
            x = rearrange(x, "b s n d -> b s (n d)", n=self.num_heads_local)
      
        # split_x -> full_x
        x = gather_forward_split_backward_unbalance_tp(x, self.tp_group, self.chunk_list)

        out = self.o(x)
    
        if use_dilated:
            out = rearrange(out, "(b d) (n l) c -> b (n d l) c", l=L, d=dilated_length)
            if pad_len != 0:
                out = out[:, :-pad_len]
        
        return out

class SelfAttentionTP(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, dilated_length=1, window_size=3, attend_k0=False, attend_k0_with_module=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.tp_group = parallel_state.get_context_parallel_group()
        self.tp_size = parallel_state.get_context_parallel_world_size()
    
        assert num_heads % self.tp_size == 0, "num_heads must be divisible by tp_size"
        self.num_heads_local = num_heads // self.tp_size
        self.head_dim = dim // num_heads
        self.inner_dim = self.num_heads_local * self.head_dim  

        self.dilated_length = dilated_length
        self.window_size = window_size
        self.attend_k0 = attend_k0

        self.q = TPLinearFullWeight(dim, dim, tp_group=self.tp_group)
        self.k = TPLinearFullWeight(dim, dim, tp_group=self.tp_group)
        self.v = TPLinearFullWeight(dim, dim, tp_group=self.tp_group)
    
        self.o = nn.Linear(dim, dim)

        self.norm_q = FusedRMSNorm(dim, eps=eps)
        self.norm_k = FusedRMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads_local)

        # print(f"self attn TP")

    def extra_repr(self):
        return f'dilated_length={self.dilated_length}, window_size={self.window_size}, tp_size={self.tp_size}'

    def forward(self, x, f, freqs, L=1):
        dilated_length = self.dilated_length
    
        l_q = self.q(x)
        l_k = self.k(x)

        # TODO: merge gpu communications
        # split_x -> full_x
        l_q = gather_forward_split_backward_tp(l_q, self.tp_group)
        l_k = gather_forward_split_backward_tp(l_k, self.tp_group)
        
        q = self.norm_q(l_q)
        k = self.norm_k(l_k)

        # TODO: merge gpu communications
        # full_x -> split_x
        q = split_forward_gather_backward_tp(q, self.tp_group)
        k = split_forward_gather_backward_tp(k, self.tp_group)

        v = self.v(x)
    
        q = rope_apply_for3d(q, f, freqs, self.num_heads_local)
        k = rope_apply_for3d(k, f, freqs, self.num_heads_local)

        use_dilated = dilated_length > 1 and x.shape[1] // (dilated_length * L) > 1
        
        if self.attend_k0:
            fk = k[:, :L]
            fv = v[:, :L]
        
        if use_dilated:     
            assert x.shape[1] % L == 0, "L should equal to the num of tokens per frame"
            pad_len = dilated_length * L - x.shape[1] % (dilated_length * L)
            if pad_len != 0:
                q = F.pad(q, (0, 0, 0, pad_len))
                k = F.pad(k, (0, 0, 0, pad_len))
                v = F.pad(v, (0, 0, 0, pad_len))
        
            q = rearrange(q, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            k = rearrange(k, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)
            v = rearrange(v, "b (n d l) c -> (b d) (n l) c", l=L, d=dilated_length)

            if self.attend_k0:
                fk = fk.unsqueeze(1).expand(-1, dilated_length, -1, -1).flatten(0, 1)
                fv = fv.unsqueeze(1).expand(-1, dilated_length, -1, -1).flatten(0, 1)

        if not self.attend_k0:
            x = self.attn(q, k, v, window_size=(L*self.window_size, L*self.window_size))
        else:
            q = rearrange(q, "b s (n d) -> b s n d", n=self.num_heads_local)
            k = rearrange(k, "b s (n d) -> b s n d", n=self.num_heads_local)
            v = rearrange(v, "b s (n d) -> b s n d", n=self.num_heads_local)
            x, probs = flash_attention(
                q=q, k=k, v=v, num_heads=self.num_heads_local, 
                window_size=(L*self.window_size, L*self.window_size), return_attn_probs=True
            )

            fk = rearrange(fk, "b s (n d) -> b s n d", n=self.num_heads_local)
            fv = rearrange(fv, "b s (n d) -> b s n d", n=self.num_heads_local)
            x_k0, probs_k0 = flash_attention(
                q=q, k=fk, v=fv, num_heads=self.num_heads_local, return_attn_probs=True
            )
            probs = probs.transpose(1, 2)
            probs_k0 = probs_k0.transpose(1, 2)
            lse_total = torch.logaddexp(probs, probs_k0)
            w = torch.exp(probs - lse_total).to(x.dtype).unsqueeze(-1)
            w_k0 = torch.exp(probs_k0 - lse_total).to(x.dtype).unsqueeze(-1)
            x = x * w + x_k0 * w_k0
            x = rearrange(x, "b s n d -> b s (n d)", n=self.num_heads_local)
        
        # split_x -> full_x
        x = gather_forward_split_backward_tp(x, self.tp_group)

        out = self.o(x)
    
        if use_dilated:
            out = rearrange(out, "(b d) (n l) c -> b (n d l) c", l=L, d=dilated_length)
            if pad_len != 0:
                out = out[:, :-pad_len]
        
        return out
    


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False, sp_group=None, block_idx=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.sp_group = sp_group
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = FusedRMSNorm(dim, eps=eps, tp_group=sp_group)
        self.norm_k = FusedRMSNorm(dim, eps=eps, tp_group=None)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = FusedRMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)

        self.block_idx = block_idx
        self.global_rank = dist.get_rank() if dist.is_initialized() else 0
        self.context_group_size = dist.get_world_size(group=sp_group) if dist.is_initialized() else 1

        self.save = False
        if self.save:
            self.recorder = GradRecorder(
                name=f"CrossAttn_{self.block_idx}",
                rank=self.global_rank,
                save_dir=f"single_grads" if (not dist.is_initialized() or dist.get_world_size(group=sp_group) == 1) else "parallel_grads"
            )

    def forward(self, x: torch.Tensor, y: torch.Tensor, attn_mask=None):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y

        if attn_mask is not None:
            # [B, S] to [B, 1, L, S]
            B, L, S = x.shape[0], x.shape[1], ctx.shape[1]
            attn_mask = attn_mask.view(B, 1, 1, S).expand(B, 1, L, S)

        def _all_reduce_grad(g):
            '''Small parameters are replicated on every rank and synchronized after the computation.'''
            if g is None:
                return None
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(g, op=dist.ReduceOp.SUM, group=self.sp_group)
            return g

        if self.save: x.register_hook(self.recorder.hook("cross_attn_input_x",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
        q = self.norm_q(self.q(x))
        if self.save: q.register_hook(self.recorder.hook("q_after_norm_q",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
        k = self.norm_k(self.k(ctx))
        # k.register_hook(_all_reduce_grad)
        if self.save: k.register_hook(self.recorder.hook("k_after_norm_k"))
        v = self.v(ctx)
        # v.register_hook(_all_reduce_grad)

        if self.sp_group is not None:
            if k.requires_grad:
                k = sync_grad_sp('cross_attn_k',k, group=self.sp_group)
            if v.requires_grad:
                v = sync_grad_sp('cross_attn_v',v, group=self.sp_group)

        if self.save: v.register_hook(self.recorder.hook("v_after_linear"))
        x = self.attn(q, k, v, attn_mask=attn_mask)
        if self.save: x.register_hook(self.recorder.hook("x_after_attn",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y

        if self.save:
            out = self.o(x)
            out.register_hook(self.recorder.hook("out_x_after_linear",slice_meta={
                "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
            return out
        else:
            return self.o(x)


class GateModule(nn.Module):
    def __init__(self,):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


def _distribute_input_sp(x, context_group):
    """Scatter the input across GPUs."""

    context_group_world_size = dist.get_world_size(group=context_group)
    context_group_rank = dist.get_rank(group=context_group)
    if context_group_world_size <= 1:
        return x
        
    B, N, D = x.shape
    
    assert N % context_group_world_size == 0, 'cannot split tensor {} vs {}'.format(x.shape, context_group_world_size)

    local_dim = N // context_group_world_size
    start_idx = context_group_rank * local_dim
    end_idx = start_idx + local_dim if context_group_rank != context_group_world_size - 1 else N
    
    # local_x = x[:, start_idx:end_idx, :].contiguous()
    local_x = x[:, start_idx:end_idx, :].contiguous()
    
    return local_x

def _gather_input_sp(x, context_group):
    context_group_world_size = dist.get_world_size(group=context_group)
    context_group_rank = dist.get_rank(group=context_group)
    if context_group_world_size <= 1:
        return x
    
    B, N_local, D = x.shape
    start_idx = context_group_rank * N_local
    end_idx = start_idx + N_local

    full_output = torch.zeros(B, N_local * context_group_world_size, D, 
                                device=x.device,
                                dtype=x.dtype)
    full_output[:, start_idx:end_idx, :] = x
    dist.all_reduce(full_output, op=dist.ReduceOp.SUM, group=context_group)

    return full_output


def _distribute_input_tp(x, context_group):
    """Scatter the input across GPUs."""

    context_group_world_size = dist.get_world_size(group=context_group)
    context_group_rank = dist.get_rank(group=context_group)
    if context_group_world_size <= 1:
        return x
        
    B, N, D = x.shape
    
    assert D % context_group_world_size == 0, 'cannot split tensor {} vs {}'.format(x.shape, context_group_world_size)

    local_dim = D // context_group_world_size
    start_idx = context_group_rank * local_dim
    end_idx = start_idx + local_dim if context_group_rank != context_group_world_size - 1 else D
    
    local_x = x[:, :, start_idx:end_idx].contiguous()
    
    return local_x

def _gather_input_tp(x, context_group):
    context_group_world_size = dist.get_world_size(group=context_group)
    context_group_rank = dist.get_rank(group=context_group)
    if context_group_world_size <= 1:
        return x
    
    B, N, D_local = x.shape
    start_idx = context_group_rank * D_local
    end_idx = start_idx + D_local

    full_output = torch.zeros(B, N , D_local * context_group_world_size,
                                device=x.device,
                                dtype=x.dtype)
    full_output[:, :, start_idx:end_idx] = x
    dist.all_reduce(full_output, op=dist.ReduceOp.SUM, group=context_group)

    return full_output



class _GatherForwardSplitBackward_SP(torch.autograd.Function):
    """Gather the input from model parallel region and concatenate.

    Args:
        input_: input matrix.
        process_group: parallel mode.
        dim: dimension
    """

    @staticmethod
    def forward(ctx, input_, group):
        ctx.context_group = group
        return _gather_input_sp(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output # * dist.get_world_size(ctx.context_group)
        return _distribute_input_sp(grad_output, ctx.context_group), None


class _SplitForwardGatherBackward_SP(torch.autograd.Function):
    """
    Split the input and keep only the corresponding chuck to the rank.

    Args:
        input_: input matrix.
        process_group: parallel mode.
        dim: dimension
    """

    @staticmethod
    def forward(ctx, input_, group):
        ctx.context_group = group
        return _distribute_input_sp(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output #/ dist.get_world_size(ctx.context_group)
        return _gather_input_sp(grad_output, ctx.context_group), None


class _GatherForwardSplitBackward_TP(torch.autograd.Function):
    """Gather the input from model parallel region and concatenate.

    Args:
        input_: input matrix.
        process_group: parallel mode.
        dim: dimension
    """

    @staticmethod
    def forward(ctx, input_, group):
        ctx.context_group = group
        return _gather_input_tp(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        # TP do not need to scale the grad_output
        return _distribute_input_tp(grad_output, ctx.context_group), None


class _SplitForwardGatherBackward_TP(torch.autograd.Function):
    """
    Split the input and keep only the corresponding chuck to the rank.

    Args:
        input_: input matrix.
        process_group: parallel mode.
        dim: dimension
    """

    @staticmethod
    def forward(ctx, input_, group):
        ctx.context_group = group
        return _distribute_input_tp(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        # TP do not need to scale the grad_output
        return _gather_input_tp(grad_output, ctx.context_group), None


def split_forward_gather_backward_sp(input_, group):
    return _SplitForwardGatherBackward_SP.apply(input_, group)


def gather_forward_split_backward_sp(input_, group):
    return _GatherForwardSplitBackward_SP.apply(input_, group)


def split_forward_gather_backward_tp(input_, group):
    return _SplitForwardGatherBackward_TP.apply(input_, group)


def gather_forward_split_backward_tp(input_, group):
    return _GatherForwardSplitBackward_TP.apply(input_, group)


class _GradientSync_SP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, name, input, group):
        ctx.group = group
        ctx.name = name
        return input

    @staticmethod
    def backward(ctx, grad_output):
        # synchronize gradients in the backward pass)
        if ctx.group is not None:
            # print(f'reduce grad for {ctx.name}')
            dist.all_reduce(grad_output, op=dist.ReduceOp.SUM, group=ctx.group)
        # grad_output /= dist.get_world_size(group=ctx.group)
        return None, grad_output, None

def sync_grad_sp(name, input, group):
    return _GradientSync_SP.apply(name, input, group)

class DiTBlock(nn.Module):

    def __init__(
        self,
        # *************************
        # block params
        has_image_input: bool,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        use_linear_attn=True,
        dilated_length=1,
        window_size=3,
        gated_delta_chunk_size=10240,
        # *************************
        # seq parallel params
        block_idx=-1,
        gateddeltanet_layer_idx = -1,
        is_first_block=False,
        is_last_block=False,
        use_seq_parallel=False,
        use_tp_in_getaeddeltanet=False,
        use_tp_in_self_attn=False,
        attend_k0=False,
        attend_k0_with_module=False,
        tp_chunk_list=None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.use_linear_attn = use_linear_attn
        self.gated_delta_chunk_size = gated_delta_chunk_size

        self.block_idx=block_idx
        self.is_first_block=is_first_block
        self.is_last_block=is_last_block
        self.use_seq_parallel=use_seq_parallel
        
        self.use_tp_in_getaeddeltanet = use_tp_in_getaeddeltanet
        self.use_tp_in_self_attn = use_tp_in_self_attn

        self.tp_chunk_list = tp_chunk_list
        self.use_unbalance_TP = self.tp_chunk_list is not None
        if self.use_seq_parallel or use_tp_in_getaeddeltanet or use_tp_in_self_attn:
            self.context_group_rank = parallel_state.get_context_parallel_rank()
            self.context_group_size = parallel_state.get_context_parallel_world_size()
            self.context_group = parallel_state.get_context_parallel_group()
        else:
            self.context_group_rank = 0  # rank 0 when not distributed
            self.context_group_size = 1  # world size 1 when not distributed
            self.context_group = None

        if is_first_block:
            print(f'{self.__class__.__name__} use_seq_parallel: {use_seq_parallel} context_group_size: {self.context_group_size}')

        if self.use_linear_attn:
            assert gateddeltanet_layer_idx >= 0

            if self.use_tp_in_getaeddeltanet:
                self.gated_delta = GatedDeltaNetWithTP(
                    hidden_size=dim,
                    num_heads=num_heads,
                    mode="chunk",
                    use_gate=True,
                    norm_eps=eps,
                    tp_num_splits=self.context_group_size,
                    tp_chunk_list=self.tp_chunk_list,
                    tp_group=self.context_group,
                    layer_idx=gateddeltanet_layer_idx,
                )
            else:
                self.gated_delta = GatedDeltaNet(hidden_size=dim, 
                                                num_heads=num_heads,
                                                mode='chunk', 
                                                use_gate=True,
                                                norm_eps=eps,
                                                layer_idx=gateddeltanet_layer_idx,
                                                )
        else:
            assert gateddeltanet_layer_idx == -1
            if self.use_tp_in_self_attn:
                # if attend_k0:
                #     raise NotImplementedError('SelfAttentionTP not support attend_k0 yet!!!')
                if not self.use_unbalance_TP:
                    self.self_attn = SelfAttentionTP(dim, num_heads, eps, dilated_length=dilated_length, window_size=window_size, attend_k0=attend_k0,attend_k0_with_module=attend_k0_with_module)
                else:
                    self.self_attn = SelfAttentionUnbalanceTP(dim, num_heads, self.tp_chunk_list, eps, dilated_length=dilated_length, window_size=window_size, attend_k0=attend_k0,attend_k0_with_module=attend_k0_with_module)

            else:
                self.self_attn = SelfAttention(dim, num_heads, eps, dilated_length=dilated_length, window_size=window_size, attend_k0=attend_k0,attend_k0_with_module=attend_k0_with_module)

        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input, sp_group=self.context_group, block_idx=self.block_idx)

        self.self_attn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.cross_attn_norm = nn.LayerNorm(dim, eps=eps)
        self.ffn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)

        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), 
            ACT2CLS['silu'](),
            nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

        def backward_hook(grad,name = None):
            if grad is None:
                return None
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=self.context_group)
            # grad /= dist.get_world_size(group=self.context_group)

            torch.cuda.empty_cache()
            return grad
        
        if self.context_group_size > 1:
            for name, p in self.ffn.named_parameters():
                if not p.requires_grad:
                    continue
                hook = partial(backward_hook, name="ffn " + name)
                p.register_hook(hook)
            for name, p in self.cross_attn.named_parameters():
                if not p.requires_grad:
                    continue
                if 'k.' in name or 'v.' in name or 'norm_k.' in name:
                    # norm_k will auto skip, cause is a fusedRMSNorm
                    # print(f"remove {name} of parameter reduce!")
                    continue
                hook = partial(backward_hook, name="cross_attn " + name)
                p.register_hook(hook)
            for name, p in self.cross_attn_norm.named_parameters():
                if not p.requires_grad:
                    continue
                hook = partial(backward_hook, name="cross_attn_norm " + name)
                p.register_hook(hook)
            # hook = partial(backward_hook, name="modulation")
            # self.modulation.register_hook(hook)

        self.save = False
        if self.save:
            self.global_rank = dist.get_rank() if dist.is_initialized() else 0
            self.recorder = GradRecorder(
                name=f"DitBlock_{self.block_idx}",
                rank=self.global_rank,
                save_dir=f"single_grads" if (not dist.is_initialized() or self.context_group_size == 1) else "parallel_grads"
            )

    def forward(self, x, context, t_mod, freqs, grid_size, context_mask=None):

        (f, h, w) = grid_size
        B, _, D = x.shape # [B, num_frames*len, dim]
        L = h * w  # len of each frame

        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        # if self.use_seq_parallel and t_mod.requires_grad:
            # t_mod = sync_grad_sp("t_mod", t_mod, self.context_group)
        if self.save: t_mod.register_hook(self.recorder.hook("t_mod"))
        # scale & gate
        scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
                scale_msa.squeeze(2), shift_msa.squeeze(2), gate_msa.squeeze(2),
                scale_mlp.squeeze(2), shift_mlp.squeeze(2), gate_mlp.squeeze(2),
            )
        if self.save: 
            scale_msa.register_hook(self.recorder.hook("scale_msa"))
            shift_msa.register_hook(self.recorder.hook("shift_msa"))
            gate_msa.register_hook(self.recorder.hook("gate_msa"))
            scale_mlp.register_hook(self.recorder.hook("scale_mlp"))
            shift_mlp.register_hook(self.recorder.hook("shift_mlp"))
            gate_mlp.register_hook(self.recorder.hook("gate_mlp"))

        use_seq_parallel = self.use_seq_parallel
        if (not self.is_first_block) and use_seq_parallel:
            full_x = gather_forward_split_backward_sp(x, self.context_group)
        else:
            full_x = x
        if self.save: full_x.register_hook(self.recorder.hook("full_x_after_gather_forward"))

        # self-attention
        input_x = modulate(self.self_attn_norm(full_x), shift_msa, scale_msa)
        if self.save: input_x.register_hook(self.recorder.hook("input_x_after_modulate"))
        if self.use_linear_attn:
            # chunk_size = 10240  # tune to the available GPU memory
            if input_x.shape[1] > self.gated_delta_chunk_size:
                cache = fla_Cahce.from_legacy_cache()
                outputs = []
                for start in range(0, input_x.shape[1], self.gated_delta_chunk_size):
                    x_chunk = input_x[:, start:start+self.gated_delta_chunk_size, :]
                    # if start == 0:
                    #     past_key_values = None

                    out_chunk, _, cache = self.gated_delta(
                        x_chunk,
                        past_key_values=cache,
                        use_cache=True
                    )
                    outputs.append(out_chunk)
                attn_out = torch.cat(outputs, dim=1)
            else:
                attn_out, _, _ = self.gated_delta(input_x)
        else:
            attn_out = self.self_attn(input_x, f, freqs, L=L)
        if self.save: attn_out.register_hook(self.recorder.hook("attn_out_after_self_attn"))
        full_x = self.gate(full_x, gate_msa, attn_out)
        if self.save: full_x.register_hook(self.recorder.hook("full_x_after_self_attn_gate"))

        # print(f'full_x: {full_x.shape}')

        if use_seq_parallel:
            distributed_x = split_forward_gather_backward_sp(full_x, self.context_group)
        else:
            distributed_x = full_x

        if self.save: distributed_x.register_hook(self.recorder.hook("distributed_x_after_split_forward",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank , "world_size": self.context_group_size}))
        if use_seq_parallel:
            start_idx = self.context_group_rank * distributed_x.shape[1]
            end_idx = (self.context_group_rank + 1) * distributed_x.shape[1]
        # cross-attention
        distributed_input_x = self.cross_attn_norm(distributed_x)

        if self.save:
            distributed_input_x.register_hook(self.recorder.hook("distributed_input_x_after_cross_attn_norm",slice_meta={
                "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
            context.register_hook(self.recorder.hook("context_after_sync_grad_sp"))
        if self.use_seq_parallel and context.requires_grad:
            # context = sync_grad_sp('context', context, self.context_group)
            shift_mlp = sync_grad_sp('shift_mlp', shift_mlp, self.context_group)
            scale_mlp = sync_grad_sp('scale_mlp', scale_mlp, self.context_group)
            gate_mlp = sync_grad_sp('gate_mlp', gate_mlp, self.context_group)

        attn_out = self.cross_attn(distributed_input_x, context, attn_mask=context_mask)
        if self.save: attn_out.register_hook(self.recorder.hook("attn_out_after_cross_attn",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
        distributed_x = distributed_x + attn_out

        if len(t_mod.shape) == 4 and use_seq_parallel:
            # t_mod: [1,6944 * N, 6,2560]
            # distributed_x: [1,6944,2560]
            # shift_mlp & shift_mlp: [1,6944 * N,2560]
            distributed_input_x = modulate(self.ffn_norm(distributed_x), shift_mlp[:, start_idx:end_idx,:], scale_mlp[:, start_idx:end_idx,:])
            # print(f't_mod: {t_mod.shape} || distributed_input_x: {distributed_input_x.shape} distributed_x : {distributed_x.shape} shift_mlp: {shift_mlp.shape} scale_mlp: {scale_mlp.shape}')
        else:
            # t_mod: [1,6,2560]
            # distributed_x: [1,6944,2560]
            # shift_mlp & shift_mlp: [1, 1 ,2560]
            distributed_input_x = modulate(self.ffn_norm(distributed_x), shift_mlp, scale_mlp)
            # print(f't_mod: {t_mod.shape} || distributed_input_x: {distributed_input_x.shape} distributed_x : {distributed_x.shape} shift_mlp: {shift_mlp.shape} scale_mlp: {scale_mlp.shape}')

        if self.save: distributed_input_x.register_hook(self.recorder.hook("distributed_input_x_after_modulate",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
        distributed_ffn_out = self.ffn(distributed_input_x)
        if self.save: distributed_ffn_out.register_hook(self.recorder.hook("distributed_ffn_out_after_ffn",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
        if len(t_mod.shape) == 4 and use_seq_parallel:
            distributed_x = self.gate(distributed_x, gate_mlp[:, start_idx:end_idx,:], distributed_ffn_out)
        else:
            distributed_x = self.gate(distributed_x, gate_mlp, distributed_ffn_out)

        if self.save: distributed_x.register_hook(self.recorder.hook("distributed_x_after_gate",slice_meta={
            "is_sharded": True, "dim": 1, "rank": self.global_rank, "world_size": self.context_group_size}))
        if self.is_last_block and use_seq_parallel:
            full_x = gather_forward_split_backward_sp(distributed_x, self.context_group)
            return full_x

        return distributed_x


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            ACT2CLS['silu'](),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


def build_2d_sincos_pos_embed(embed_dim: int, h: int, w: int, device=None, dtype=None):
    """
    (1, h*w, embed_dim)  2D sin-cos positional embedding.
    """
    assert embed_dim % 4 == 0, "embed_dim must be divisible by 4."
    device = device or "cpu"
    dtype = dtype or torch.float32

    y = torch.arange(h, device=device, dtype=dtype)
    x = torch.arange(w, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")  # (h, w)
    yy = yy.reshape(-1)
    xx = xx.reshape(-1)

    dim_each = embed_dim // 2
    omega = torch.arange(dim_each // 2, device=device, dtype=dtype)
    omega = 1.0 / (10000 ** (omega / (dim_each // 2)))

    out_y = yy[:, None] * omega[None, :]
    out_x = xx[:, None] * omega[None, :]

    pos_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1)  # (h*w, dim_each)
    pos_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1)  # (h*w, dim_each)

    pos = torch.cat([pos_y, pos_x], dim=1).unsqueeze(0)  # (1, h*w, embed_dim)
    return pos


class PosEmbed2D(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor, h: int, w: int):
        # x: (B, N, C), N = h*w
        B, N, C = x.shape
        assert C == self.embed_dim and N == h * w
        pos = build_2d_sincos_pos_embed(C, h, w, device=x.device, dtype=torch.float32)
        return x + pos.to(x.dtype)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)).chunk(2, dim=2)
            x = (self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2)))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
            x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


class ACEWorldDiT(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        add_control_adapter: bool = False,
        in_dim_control_adapter: int = 24,
        window_size = 3,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
        fuse_vae_embedding_in_latents: bool = False,
        dilated_lengths = [1, 1, 6, 1],
        gated_delta_chunk_size=10240,
        use_first_frame_cond: bool = False,
        use_seq_parallel=False,
        use_tp_in_getaeddeltanet=False,
        use_tp_in_self_attn=False,
        attend_k0=False,
        attend_k0_with_module=False,
        tp_chunk_list=None,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents
        self.use_first_frame_cond = use_first_frame_cond

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            # nn.GELU(approximate='tanh'),
            ACT2CLS['silu'](),
            nn.Linear(dim, dim),
        )
        if self.use_first_frame_cond:
            # logging_once(f'use_first_frame_cond: {use_first_frame_cond}')
            self.image_downsample = nn.Sequential(
                nn.Conv2d(in_dim, dim, 3, stride=2, padding=1),
                nn.Conv2d(dim, dim, 3, stride=2, padding=1),
            )
            self.image_embedding = MLP(dim, dim, has_pos_emb=False)
            self.image_pos_embed = PosEmbed2D(dim)
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6)
        )

        _blocks = []

        use_linear_attns = [(i + 1) % 4 == 0 for i in range(num_layers)]
        gateddeltanet_layer_indexs = [-1 for _ in range(num_layers)]
        gidx = 0
        for i, vi in enumerate(use_linear_attns):
            if vi:
                gateddeltanet_layer_indexs[i] = gidx
                gidx += 1

        for i in range(num_layers):
            _block = DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps, use_linear_attn=(i + 1) % 4 == 0, dilated_length=dilated_lengths[i % 4],
                    block_idx=i,
                    gateddeltanet_layer_idx=gateddeltanet_layer_indexs[i],
                    gated_delta_chunk_size=gated_delta_chunk_size,
                    is_first_block=(i == 0),
                    is_last_block= (i == (num_layers - 1)),
                    use_seq_parallel=use_seq_parallel,
                    use_tp_in_getaeddeltanet=use_tp_in_getaeddeltanet,
                    use_tp_in_self_attn=use_tp_in_self_attn,
                    tp_chunk_list=tp_chunk_list,
                    attend_k0=attend_k0,
                    attend_k0_with_module=attend_k0_with_module,
                    window_size=window_size,
            )
            _block.register_full_backward_hook(cacher_hook)
            _blocks.append(_block)
        self.blocks = nn.ModuleList(_blocks)
        print(f'{self.__class__.__name__} use_seq_parallel: {use_seq_parallel}')
        print(f'{self.__class__.__name__} use_tp_in_getaeddeltanet: {use_tp_in_getaeddeltanet}')
        print(f'{self.__class__.__name__} use_tp_in_self_attn: {use_tp_in_self_attn}')
        print(f'{self.__class__.__name__} attend_k0: {attend_k0}')
        print(f'{self.__class__.__name__} attend_k0_with_module: {attend_k0_with_module}')
        print(f'{self.__class__.__name__} gated_delta_chunk_size: {gated_delta_chunk_size}')
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads

        self.freqs = precompute_freqs_cis_3d(head_dim)
        # self.freqs = precompute_freqs_cis(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.control_adapter = None

    def patchify(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None):
        x = self.patch_embedding(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        grid_size = x.shape[2:]
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        return x, grid_size  # x, grid_size: (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                context_mask: Optional[torch.Tensor] = None,
                clip_feature: Optional[torch.Tensor] = None,
                y: Optional[torch.Tensor] = None,
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                first_frame_latent: Optional[torch.Tensor] = None,
                **kwargs,
                ):
        
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        if first_frame_latents is not None and self.use_first_frame_cond:
            # shape: (b, c, t, h, w)
            first_frame_latents = first_frame_latents.to(context.device)
            img_context = self.image_downsample(first_frame_latents.squeeze(2))
            fb, fc, fh, fw = img_context.shape
            img_context = img_context.flatten(2).transpose(-2, -1)
            img_context = self.image_embedding(img_context)
            img_context = self.image_pos_embed(img_context, h=fh, w=fw)
            context = torch.cat([img_context, context], dim=1)
            if context_mask is not None:
                context_mask = torch.cat([
                    torch.ones(context.shape[0], img_context.shape[1], dtype=context_mask.dtype, device=context_mask.device),
                    context_mask
                ], dim=1)
        
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)

        x, (f, h, w) = self.patchify(x)
        grid_size = (f, h, w)

        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        # freqs = self.freqs[:(h*w+1)].unsqueeze(1).to(x.device)
        
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward

        for block in self.blocks:
            if self.training and use_gradient_checkpointing:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x, context, t_mod, freqs, grid_size, context_mask=context_mask,
                            use_reentrant=False,
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, context, t_mod, freqs, grid_size, context_mask=context_mask,
                        use_reentrant=False,
                    )
            else:
                x = block(x, context, t_mod, freqs, grid_size, context_mask=context_mask)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
