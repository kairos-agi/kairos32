# SPDX-License-Identifier: Apache-2.0
"""Kairos post-training (multi-node, accelerate + DeepSpeed ZeRO-1).

    accelerate launch --config_file configs/accelerate/zero1.yaml \
        --num_processes 16 --num_machines 2 --machine_rank $RANK \
        --main_process_ip $MASTER_ADDR --main_process_port $MASTER_PORT \
        tools/train.py --config configs/posttrain/example_lerobot.py --work_dir work/my_run

Every ``save_steps`` it writes ``step-N.safetensors`` (training weights) and
``step-N-ema.safetensors`` (EMA, use this one for evaluation); every ``save_steps_opt`` also
the full training state ``step-N/`` used to resume. Re-running the same command resumes from
the newest ``step-N/`` in the work dir.

The EMA is kept in FP32, sharded over the GPUs and updated in place
(kairos/commons/trainers/gpu_sharded_ema.py); ``trainer_cfg.ema_impl = 'cpu'`` keeps it on rank 0's CPU.
"""
from __future__ import annotations

import argparse
import gc
import os
import re
import time
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from megatron.core import parallel_state
from mmengine.config import Config
from mmengine.dist import get_dist_info, init_dist
from torch.utils.data import DataLoader, DistributedSampler

from kairos.commons.trainers.action_collation import canonicalize_action_batch, prepare_action_collation
from kairos.commons.trainers.gpu_sharded_ema import GpuShardedEMA
from kairos.commons.trainers.metric_logger import TensorboardMetricLogger
from kairos.commons.trainers.samplers.distributed_weighted_sampler import DistributedWeightedSampler
from kairos.datasets import build_dataset
from kairos.pipelines import build_model_pipeline
from kairos.pipelines.diffsynth._impl.trainers.utils import (
    ModelLogger, init_ema_state_dict_from_model, load_ema_state_dict, update_ema_state_dict_from_model_params)
from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import META_KEY, checkpoint_switches


# ----------------------------------------------------------------------------- collation
def _collate_value(values, key):
    values = [torch.as_tensor(v) if isinstance(v, np.ndarray) else v for v in values]
    try:
        return torch.utils.data.default_collate(values)
    except Exception as exc:
        shapes = [getattr(v, 'shape', type(v).__name__) for v in values[:8]]
        raise RuntimeError(f'cannot collate key {key!r}; first values: {shapes}') from exc


def collate_samples(samples):
    """Batch a list of samples. Videos (lists of PIL images) and prompts stay lists."""
    samples, action_bucket_key = prepare_action_collation(samples)
    keys = list(samples[0].keys())
    res = {k: [s.get(k) for s in samples] for k in keys}
    passthrough = {'video', 'prompt', 'filename'}
    if action_bucket_key is not None:
        passthrough.update(canonicalize_action_batch(res, action_bucket_key))
    for key in ('num_frames', 'width', 'height', 'condition_type'):
        if key in res:
            if len(set(res[key])) != 1:
                raise ValueError(f'{key} differs inside one batch')
            res[key] = res[key][0]
            passthrough.add(key)
    for key in list(res):
        if key in passthrough:
            continue
        if any(v is None for v in res[key]):
            raise RuntimeError(f'missing {key!r} in some samples of the batch')
        res[key] = _collate_value(res[key], key)
    return res


# ----------------------------------------------------------------------------- schedule
def warmup_lr_fn(step, warmup_steps=1000, min_alpha=0.01):
    """Linear warm-up from ``min_alpha`` to 1, then constant. ``step`` counts scheduler calls."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return 1.0
    return min_alpha + (1.0 - min_alpha) * step / warmup_steps


def latest_state_step(work_dir):
    """Step of the newest full training state ``step-N/`` in the work dir, or None."""
    steps = [int(m.group(1)) for name in os.listdir(work_dir)
             if (m := re.fullmatch(r'step-(\d+)', name)) and os.path.isdir(os.path.join(work_dir, name))]
    return max(steps) if steps else None


def parse_args():
    p = argparse.ArgumentParser(description='Kairos post-training')
    p.add_argument('--config', required=True)
    p.add_argument('--work_dir', required=True)
    return p.parse_args()


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    init_dist(launcher='pytorch', timeout=1800)
    rank, world_size = get_dist_info()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    from transformers import set_seed
    set_seed(42)

    cfg = Config.fromfile(args.config, lazy_import=False)   # also works in venv / uv environments
    work_dir = args.work_dir
    os.makedirs(work_dir, exist_ok=True)
    tcfg = cfg.trainer_cfg
    parallel_state.initialize_model_parallel(context_parallel_size=1)

    accelerator = Accelerator(
        project_dir=work_dir,
        gradient_accumulation_steps=tcfg.get('gradient_accumulation_steps', 1),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=tcfg.get('find_unused_parameters', False))],
    )
    metric_logger = TensorboardMetricLogger(output_dir=work_dir, enabled=accelerator.is_main_process)

    # ------------------------------------------------------------------ data
    dataset = build_dataset(cfg.data.train)
    accelerator.print(f'dataset: {type(dataset).__name__}, {len(dataset)} windows')
    dl_cfg = deepcopy(cfg.data_loader.train)
    dl_cfg.pop('type', None)
    dl_cfg.pop('collate_fn', None)
    sampler_cfg = dict(dl_cfg.pop('sampler', None) or dict(type='DistributedSampler', shuffle=True))
    sampler_type = sampler_cfg.pop('type')
    samplers = dict(DistributedSampler=DistributedSampler, DistributedWeightedSampler=DistributedWeightedSampler)
    if sampler_type not in samplers:
        raise ValueError(f'unsupported sampler {sampler_type}; use one of {sorted(samplers)}')
    sampler = samplers[sampler_type](dataset=dataset, num_replicas=world_size, rank=rank, **sampler_cfg)
    dataloader = DataLoader(dataset, sampler=sampler, collate_fn=collate_samples, **dl_cfg)

    # ------------------------------------------------------------------ model
    pipeline = build_model_pipeline(cfg.pipeline)
    model = pipeline.model
    optim_cfg = dict(tcfg.optimizer)
    if optim_cfg.pop('type', 'AdamW') != 'AdamW':
        raise ValueError('only AdamW is supported')
    optimizer = torch.optim.AdamW(model.trainable_modules(), **optim_cfg)
    # A scheduler prepared by accelerate advances num_processes times per optimizer step,
    # so the warm-up length (given in optimizer steps) is scaled the same way.
    warmup = int(dict(tcfg.scheduler).get('warmup_optimizer_steps', 0)) * accelerator.num_processes
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: warmup_lr_fn(s, warmup))

    micro = tcfg.get('overide_train_micro_batch_size_per_gpu', 0)
    if micro and accelerator.state.deepspeed_plugin is not None:
        accelerator.state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = micro
    if model.zero3_training:
        raise ValueError('ZeRO-3 is not supported by this trainer; use configs/accelerate/zero1.yaml')
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    use_ema = tcfg.get('use_ema', True)
    ema_decay = tcfg.get('ema_decay', 0.999)
    ema_update_step = tcfg.get('ema_update_step', 5)
    model_logger = ModelLogger(output_path=work_dir, use_ema=use_ema, ema_decay=ema_decay,
                               ema_update_step=ema_update_step, **tcfg.get('model_logger', {}))
    save_steps = tcfg.save_steps
    save_steps_opt = tcfg.get('save_steps_opt', save_steps)
    if save_steps_opt % save_steps:
        raise ValueError('save_steps_opt must be a multiple of save_steps')
    max_steps = tcfg.max_steps

    # ------------------------------------------------------------------ resume
    start_epoch, skip_batches = 0, 0
    resume_step = latest_state_step(work_dir)
    if resume_step is not None:
        accelerator.print(f'resuming from {work_dir}/step-{resume_step}')
        accelerator.load_state(os.path.join(work_dir, f'step-{resume_step}'))
        model_logger.num_steps = resume_step
        start_epoch, skip_batches = divmod(resume_step, len(dataloader))
    ema_impl = tcfg.get('ema_impl', 'gpu_sharded')
    if ema_impl not in ('gpu_sharded', 'cpu'):
        raise ValueError(f"trainer_cfg.ema_impl must be 'gpu_sharded' or 'cpu', got {ema_impl!r}")
    ema_check = os.environ.get('KAIROS_EMA_CHECK', '0') == '1'   # testing: keep both, GPU one as -ema-gpu
    gpu_ema = None
    if use_ema and ema_impl == 'gpu_sharded':
        resume_ema = os.path.join(work_dir, f'step-{resume_step}-ema.safetensors') if resume_step is not None else None
        gpu_ema = GpuShardedEMA(accelerator, model, model_logger.remove_prefix_in_ckpt, ema_decay)
        info = gpu_ema.setup(resume_ema if resume_ema and os.path.isfile(resume_ema) else None)
        accelerator.print(f'EMA: decay {ema_decay}, every {ema_update_step} steps, FP32 sharded over '
                          f'{info["ranks"]} GPUs ({info["shard_bytes"] / 2 ** 30:.2f} GiB each), '
                          f'resumed from {info["resumed_from"]}')
    if use_ema and (ema_impl == 'cpu' or ema_check):
        if accelerator.is_main_process:
            ema = None
            if resume_step is not None:
                ema = load_ema_state_dict(os.path.join(work_dir, f'step-{resume_step}-ema.safetensors'))
            if ema is None:
                ema = init_ema_state_dict_from_model(accelerator, model, model_logger)
            model_logger.ema_state_dict = ema
            print(f'EMA: decay {ema_decay}, every {ema_update_step} steps, {len(ema)} tensors (CPU)')
        dist.barrier()

    # ------------------------------------------------------------------ loop
    accelerator.print('start training')
    losses = []
    for epoch in range(start_epoch, 10 ** 9):
        if model_logger.num_steps >= max_steps:
            break
        sampler.set_epoch(epoch)
        loader = dataloader
        if epoch == start_epoch and skip_batches:
            loader = accelerator.skip_first_batches(dataloader, num_batches=skip_batches)
        t_data = time.time()
        for data in loader:
            data_time = time.time() - t_data
            with accelerator.accumulate(model):
                t0 = time.time()
                out, loss = model(data)
                # every rank must take the same decision, otherwise the collectives deadlock
                finite = torch.tensor(int(torch.isfinite(loss).all().item()), device=loss.device)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if finite.item() == 0:
                    accelerator.print('non-finite loss on at least one rank; all ranks skip this batch')
                    optimizer.zero_grad(set_to_none=True)
                    t_data = time.time()
                    continue
                gc.collect()
                torch.cuda.empty_cache()
                accelerator.backward(loss)
                grad_norm = 0.0
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if use_ema and ema_update_step > 0 and model_logger.num_steps % ema_update_step == 0:
                        if gpu_ema is not None:
                            gpu_ema.update()
                        if accelerator.is_main_process and model_logger.ema_state_dict is not None:
                            update_ema_state_dict_from_model_params(
                                accelerator, model, model_logger, model_logger.ema_state_dict, decay=ema_decay)
                model_logger.on_step_end(accelerator, model, save_steps, save_steps_opt)
                if gpu_ema is not None and model_logger.num_steps % save_steps == 0:
                    save_gpu_ema(gpu_ema, accelerator, work_dir, model_logger.num_steps, ema_check)
                loss_mean = accelerator.gather_for_metrics(loss.detach()).mean().item()
                losses = (losses + [loss_mean])[-1000:]
                lr = scheduler.get_last_lr()[0]
                if accelerator.sync_gradients:
                    scheduler.step()
                if accelerator.is_main_process:
                    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] step {model_logger.num_steps}/{max_steps} "
                          f"loss {loss_mean:.4f} (avg {np.mean(losses):.4f}) lr {lr:.2e} "
                          f"step {time.time() - t0:.2f}s data {data_time:.2f}s", flush=True)
                    metric_logger.log_scalars({'train/loss': loss_mean, 'train/loss_smooth': float(np.mean(losses)),
                                               'train/grad_norm': float(grad_norm), 'train/lr': lr},
                                              step=model_logger.num_steps)
            if model_logger.num_steps >= max_steps:
                break
            t_data = time.time()
    model_logger.on_training_end(accelerator, model, save_steps)
    if gpu_ema is not None and model_logger.num_steps % save_steps != 0:
        save_gpu_ema(gpu_ema, accelerator, work_dir, model_logger.num_steps, ema_check)
    metric_logger.close()


def save_gpu_ema(gpu_ema, accelerator, work_dir, step, check=False):
    """Write step-N-ema.safetensors from the GPU shards (collective; same keys, FP32 and metadata as the CPU EMA)."""
    switches = checkpoint_switches()
    name = f'step-{step}-ema-gpu.safetensors' if check else f'step-{step}-ema.safetensors'
    path = gpu_ema.save(os.path.join(work_dir, name), {META_KEY: switches} if switches else None)
    if accelerator.is_main_process:
        print(f'Saved EMA checkpoint {path} [GPU sharded]', flush=True)


if __name__ == '__main__':
    main()
