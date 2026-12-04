"""ZeRO-1 norm repair and numerical diagnostics for full-state continuation.

DeepSpeed 0.17.6 casts the squared L2 sum to FP32 before taking its
square root. Finite gradients can therefore produce a -1 norm sentinel,
silently defeating clipping. Keep its ordinary path unchanged and recover
that exceptional calculation using FP64, including the distributed sum.
"""
import json
import os
from pathlib import Path
import time
import types

import torch
import torch.distributed as dist

_step = -1
_attention_anomaly = False


def begin_numerical_step(step):
    global _step, _attention_anomaly
    _step, _attention_anomaly = int(step), False


def trace_action_attention(q, k, v, output, *, layer, num_heads):
    """Retain a replayable operator input only if its backward is pathological.

    Hooks return None and never replace outputs or gradients. The short action
    attention is small; retaining its Q/K/V avoids retaining whole video batches.
    """
    if os.environ.get("KAIROS_TRACE_ACTION_NUMERICS") != "1" or not output.requires_grad:
        return
    saved = {}
    # Keep only storage views, never the autograd tensors themselves. Capturing
    # q/k/v in their own hooks would form cycles and retain their upstream graph.
    inputs = tuple(tensor.detach() for tensor in (q, k, v))
    def output_gradient(grad):
        saved["grad_output"] = grad.detach().clone()
    output.register_hook(output_gradient)
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if not tensor.requires_grad:
            continue
        def input_gradient(grad, name=name):
            global _attention_anomaly
            maximum = float(grad.detach().abs().max())
            if _attention_anomaly or (maximum <= 1e12 and maximum >= 0):
                return
            _attention_anomaly = True
            root = Path(os.environ.get("KAIROS_NUMERICAL_FAILURE_DIR", "numerical_incidents"))
            root.mkdir(parents=True, exist_ok=True)
            rank = dist.get_rank() if dist.is_initialized() else 0
            path = root / f"attention_step_{_step}_rank_{rank:06d}.pt"
            payload = {"q": inputs[0].cpu(), "k": inputs[1].cpu(), "v": inputs[2].cpu(),
                       "grad_input": grad.detach().cpu(), "gradient_name": name,
                       "grad_output": saved.get("grad_output"), "num_heads": num_heads,
                       "layer": layer, "step": _step, "mask_type": "action_only@FA"}
            if payload["grad_output"] is not None:
                payload["grad_output"] = payload["grad_output"].cpu()
            torch.save(payload, path)
            record_numerics("attention_backward_anomaly", _step,
                            {"layer": layer, "gradient": name, "replay": str(path)}, fatal=False)
        tensor.register_hook(input_gradient)


def _stop_on_captured_attention_anomaly(norm):
    if float(norm) <= 1e12:
        return
    flag = torch.tensor(int(_attention_anomaly), device=norm.device, dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if bool(flag):
        fail_training_numerics("attention_backward_anomaly", _step,
                               {"norm": float(norm), "before_optimizer_update": True})


def install_stable_zero_norm(optimizer, named_parameters=()):
    import deepspeed.comm as ds_dist
    from deepspeed.runtime.zero.stage_1_and_2 import PIPE_REPLICATED, is_model_parallel_parameter

    if optimizer.cpu_offload or optimizer.partition_gradients or optimizer.has_moe_layers:
        raise RuntimeError("The validated norm repair requires ZeRO stage 1 without CPU offload")
    if not optimizer.check_grad_overflow:
        raise RuntimeError("BF16 gradient overflow checking must be enabled before prepare")
    names = {id(p): name for name, p in named_parameters}
    original = optimizer.get_grad_norm_direct
    original_global = optimizer.scaled_global_norm
    optimizer._kairos_group_norms = []

    def stable_norm(self, gradients, params, norm_type=2):
        norm = original(gradients, params, norm_type)
        if bool(torch.isfinite(norm).all()) and bool((norm >= 0).all()):
            _stop_on_captured_attention_anomaly(norm)
            self._kairos_group_norms.append(float(norm))
            return norm
        if float(norm_type) != 2.0:
            raise FloatingPointError("Non-finite gradient norm outside the validated L2 path")
        total = torch.zeros((), device=norm.device, dtype=torch.float64)
        for grad, param in zip(gradients, params):
            if hasattr(param, PIPE_REPLICATED) and param.ds_pipe_replicated:
                continue
            if is_model_parallel_parameter(param) or self.model_parallel_rank == 0:
                total += torch.linalg.vector_norm(grad.detach().double(), ord=2).square()
        ds_dist.all_reduce(total, op=ds_dist.ReduceOp.SUM, group=self.dp_process_group)
        self._model_parallel_all_reduce(tensor=total, op=ds_dist.ReduceOp.SUM)
        norm64 = total.sqrt()
        if not bool(torch.isfinite(norm64)):
            raise FloatingPointError("Non-finite gradients after FP64 norm reduction")
        _stop_on_captured_attention_anomaly(norm64)
        self._kairos_fp64_norm_recoveries = getattr(self, "_kairos_fp64_norm_recoveries", 0) + 1
        self._kairos_group_norms.append(float(norm64))
        # This path runs only on exceptional gradients. Preserve evidence of
        # the upstream trigger instead of silently treating it as ordinary work.
        regions = []
        for grad, param in zip(gradients, params):
            maximum = float(grad.detach().abs().max()) if grad.numel() else 0.0
            if maximum > 1e12:
                regions.append({"parameter": names.get(id(param), "partition"),
                                "gradient_abs_max": maximum, "elements": grad.numel()})
        record_numerics("fp64_norm_recovery", getattr(self, "_kairos_step", -1),
                        {"norm": float(norm64), "regions": regions}, fatal=False)
        return norm64

    optimizer.get_grad_norm_direct = types.MethodType(stable_norm, optimizer)

    def stable_global_norm(self, norm_type=2):
        self._kairos_group_norms = []
        norm = original_global(norm_type)
        if bool(torch.isfinite(norm)):
            return norm
        # Each group can fit in FP32 while their combined squared norm does not.
        norm64 = torch.linalg.vector_norm(torch.tensor(
            self._kairos_group_norms, device=norm.device, dtype=torch.float64))
        if not bool(torch.isfinite(norm64)):
            fail_training_numerics("nonfinite_global_norm", getattr(self, "_kairos_step", -1))
        _stop_on_captured_attention_anomaly(norm64)
        record_numerics("fp64_global_norm_recovery", getattr(self, "_kairos_step", -1),
                        {"norm": float(norm64)}, fatal=False)
        return norm64

    optimizer.scaled_global_norm = types.MethodType(stable_global_norm, optimizer)


def record_numerics(reason, step, detail, *, fatal):
    rank = dist.get_rank() if dist.is_initialized() else 0
    root = Path(os.environ.get("KAIROS_NUMERICAL_FAILURE_DIR", "numerical_incidents"))
    root.mkdir(parents=True, exist_ok=True)
    row = {"reason": reason, "step": int(step), "rank": rank, "time": time.time(),
           "fatal": bool(fatal), "detail": detail}
    path = root / f"step_{step}_{reason}_rank_{rank:06d}_{time.time_ns()}.json"
    path.write_text(json.dumps(row, indent=2) + "\n")
    if fatal:
        # Atomic first-writer latch: queued resumes must not loop on an incident.
        try:
            os.link(path, root / "STOP_AUTO_RESUME.json")
        except FileExistsError:
            pass
    if rank == 0:
        print("[numerical-health] " + json.dumps(row), flush=True)


def fail_training_numerics(reason, step, detail=None):
    record_numerics(reason, step, detail or {}, fatal=True)
    raise FloatingPointError(f"{reason} at step {step}; incident saved; auto-resume suspended")


def assert_full_state_finite(engine, step, phase):
    """Scan model/master weights and the local Adam shard before load/save acceptance."""
    zero = engine.optimizer
    entries = [(f"model_group_{i}", x) for i, x in enumerate(zero.bit16_groups_flat)]
    entries += [(f"master_group_{i}", x) for i, x in enumerate(zero.single_partition_of_fp32_groups)]
    for i, state in enumerate(zero.optimizer.state.values()):
        entries.extend((f"optimizer_{i}.{key}", value) for key, value in state.items()
                       if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()))
    bad = []
    for name, value in entries:
        checks = [part.isfinite().all() for part in value.detach().reshape(-1).split(8_000_000)]
        if checks and not bool(torch.stack(checks).all()):
            bad.append(name)
    failed = torch.tensor(int(bool(bad)), device=engine.device, dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if bool(failed):
        fail_training_numerics("invalid_full_state", step, {"phase": phase, "local_bad_tensors": bad})
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[numerical-health] full-state finite on all ranks: phase={phase} step={step}", flush=True)
