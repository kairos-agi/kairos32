import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.distributed as dist
import math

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
    # print(f"rank {context_group_rank},x shape {x.shape}, chunk_list {chunk_list}, chunk_sum_list {chunk_sum_list}, shard_dim {shard_dim}, total_dim {total_dim}, idx {start_idx}, {end_idx}")
    # if context_group_rank == 0:
    #     print(f"full output {full_output}")
    dist.all_reduce(full_output, op=dist.ReduceOp.SUM, group=context_group)

    # path_x = tmp_dir + f"/x_unbalance_tp_rank_{context_group_rank}.pt"
    # path_full_output = tmp_dir + f"/full_output_unbalance_tp_rank_{context_group_rank}.pt"
    # with open(path_x, 'wb') as f_x:
    #     torch.save(x.cpu(), f_x)
    #     print(f"save x unbalance tp rank {context_group_rank}")
    # with open(path_full_output, 'wb') as f_full_output:
    #     torch.save(full_output.cpu(), f_full_output)
    #     print(f"save full_output unbalance tp rank {context_group_rank}")

    # import pdb
    # pdb.set_trace()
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
        
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        input_2d = input.reshape(-1, input.shape[-1])

        grad_weight = grad_output_2d.t().matmul(input_2d)

        grad_bias = None
        if ctx.use_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_output_2d.sum(dim=0)

        grad_input = grad_output.matmul(weight)

        dist.all_reduce(grad_input, op=dist.ReduceOp.SUM, group=tp_group)

        return grad_input, grad_weight, grad_bias, None

class UnbalanceTPLinearFullWeight(nn.Module):
    def __init__(self, in_dim, out_dim, chunk_list, enable_bias=True, tp_group = None):
        super().__init__()

        print(f"chunk list {dist.get_rank()} {chunk_list}")
        self.global_rank = dist.get_rank()
        self.chunk_list = chunk_list
        self.enable_bias = enable_bias

        self.tp_group = tp_group
        self.tp_rank = dist.get_rank(tp_group)
        self.tp_size = dist.get_world_size(tp_group)

        self.current_device = torch.cuda.current_device()

        # print(f"size {self.tp_size} rank {len(chunk_list)}")
        if self.tp_size != len(chunk_list):
            raise RuntimeError("UnbalanceTPLinearFullWeight: tp_size does not match chunk_list")

        assert out_dim % self.tp_size == 0
        self.shard = int_list_to_sum_list(self.chunk_list)
        self.shard.insert(0,0)

        self.chunk_dim = out_dim // self.shard[-1]


        # print(f"chunk_list {self.chunk_list} shard: {self.shard}  chunk_dim {self.chunk_dim} ")
        if out_dim / self.shard[-1] != self.chunk_dim:
            raise RuntimeError("UnbalanceTPLinearFullWeight: sum(chunk_list) does not match out_dim")
        
        full = torch.empty(out_dim, in_dim, device=None, dtype=None)
        nn.init.kaiming_uniform_(full, a=math.sqrt(5))

        full_t = full.to(device=self.current_device) # default dtype=torch.float32

        # no need to broadcast if all rand seeds are aligned
        dist.broadcast(full_t, src=0)
        full = full_t.cpu()

        # only keep shard as parameter
        self.weight = nn.Parameter(full)

        # --- bias initialization ---
        if self.enable_bias:
            full_b = torch.empty(out_dim)
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(full_b, -bound, bound)
            full_b_t = full_b.to(device=self.current_device)
            dist.broadcast(full_b_t, src=0)
            full_b = full_b_t.cpu()
            self.bias = nn.Parameter(full_b)
        else:
            self.bias = None

        def backward_hook(grad):
            if grad is None:
                return None
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=self.tp_group)
            
            # grad_fp32 = grad.to(torch.float32)
            # dist.all_reduce(grad_fp32, op=dist.ReduceOp.SUM, group=self.tp_group)
            # grad = grad_fp32.to(grad.dtype)
            return grad
        
        self.weight.register_hook(backward_hook)
        if self.enable_bias: self.bias.register_hook(backward_hook)

    def forward(self, x):
        # path_input_x = tmp_dir + f"/input_x_unbalance_tp_rank_{self.tp_rank}.pt"
        # with open(path_input_x, 'wb') as f_input_x:
        #     torch.save(x.cpu(), f_input_x)

        # path_weight = tmp_dir + f"/weight_unbalance_tp_rank_{self.tp_rank}.pt"
        # with open(path_weight, 'wb') as f_weight:
        #     torch.save(self.weight.cpu(), f_weight)

        # path_bias = tmp_dir + f"/bias_unbalance_tp_rank_{self.tp_rank}.pt"
        # with open(path_bias, 'wb') as f_bias:
        #     torch.save(self.bias.cpu(), f_bias)

        start = self.shard[self.tp_rank] * self.chunk_dim
        end = self.shard[self.tp_rank + 1] * self.chunk_dim

        # print(f"rank {self.tp_rank}, x shape {x.shape}, shard {self.shard}, chunk_dim {self.chunk_dim}, idx {start} {end},weight shape {self.weight.shape}, bias shape {self.bias.shape}")
        # import pdb
        # pdb.set_trace()

        w_shard = self.weight[start:end]
        # if self.bias is None:
        if self.enable_bias:
            b_shard = self.bias[start:end]
        else:
            b_shard = None

        # print(f"rank {self.tp_rank} , start end {start}, {end}")

        return _ColumnParallelElement.apply(x, w_shard, b_shard, self.tp_group)
        # return F.linear(x, w_shard, b_shard)