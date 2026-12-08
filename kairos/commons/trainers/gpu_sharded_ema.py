# SPDX-License-Identifier: Apache-2.0
"""FP32 EMA sharded across the data-parallel ranks and updated on the GPU.

The plain EMA keeps a full FP32 copy on rank 0's CPU and copies every trainable parameter GPU -> CPU at
each update (5.3B parameters, several seconds every ``ema_update_step`` steps). Here the flattened FP32
shadow is split evenly over all ranks; at an update each rank only reads its own slice of the replicated
(ZeRO-0/1/2) parameters on the GPU:

    shadow = decay * shadow + (1 - decay) * param.float()       (same FP32 arithmetic as the CPU EMA)

An update needs no GPU -> CPU copy and no communication. At a save every rank writes its slice to
``<work_dir>/.ema-shards/<token>/<rank>.bin``; rank 0 streams them into one standard FP32 safetensors file
(``step-N-ema.safetensors``, same name, keys and metadata as the CPU EMA), checks it and publishes it with
``os.replace``. Saving therefore needs about one extra EMA size of temporary disk space, and each GPU holds
4 bytes x trainable parameters / number of ranks (about 2.6 GB with 8 GPUs, 1.3 GB with 16).

Resuming reads this rank's slice of an existing EMA file, so an EMA written by either implementation can
be resumed by either one, with any number of ranks.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import uuid
from pathlib import Path

import torch
import torch.distributed as dist


def _world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def _collective_error(error):
    rank, count = _world()
    messages = [None] * count
    if dist.is_initialized():
        dist.all_gather_object(messages, error)
    else:
        messages = [error]
    failures = [f'rank {i}: {m}' for i, m in enumerate(messages) if m]
    if failures:
        raise RuntimeError('GPU sharded EMA failed: ' + '; '.join(failures))


def schema_from_file(path):
    """(name, shape) list in data order, data start offset and metadata of a contiguous FP32 safetensors file."""
    with open(path, 'rb') as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError('truncated safetensors header')
        size = struct.unpack('<Q', raw)[0]
        if not 0 < size < 64 * 1024 * 1024:
            raise ValueError('invalid safetensors header size')
        header = json.loads(f.read(size))
    entries = []
    for name, item in header.items():
        if name == '__metadata__':
            continue
        if item['dtype'] != 'F32':
            raise ValueError(f'expected an FP32 EMA, {name} is {item["dtype"]}')
        a, b = item['data_offsets']
        if a % 4 or b - a != math.prod(item['shape']) * 4:
            raise ValueError(f'invalid tensor span: {name}')
        entries.append((a, name, item['shape'], b))
    entries.sort()
    offset, schema = 0, []
    for a, name, shape, b in entries:
        if a != offset:
            raise ValueError('non-contiguous safetensors data')
        schema.append((name, list(shape)))
        offset = b
    if os.path.getsize(path) != 8 + size + offset:
        raise ValueError('incomplete safetensors file')
    return schema, 8 + size, header.get('__metadata__', {})


def _bounds(total, rank, count):
    return total * rank // count, total * (rank + 1) // count


def _portions(schema, rank, count):
    total = sum(math.prod(shape) for _, shape in schema)
    lo, hi = _bounds(total, rank, count)
    offset, out = 0, []
    for name, shape in schema:
        n = math.prod(shape)
        a, b = max(lo, offset), min(hi, offset + n)
        if a < b:
            out.append((name, a - offset, b - offset, a - lo, b - lo))
        offset += n
    return lo, hi, out


def _all_finite(t):
    flat = t.reshape(-1)
    return all(torch.isfinite(c).all().item() for c in flat.split(1 << 20))


class GpuShardedEMA:
    def __init__(self, accelerator, model, remove_prefix=None, decay=0.999):
        if getattr(model, 'zero3_training', False):
            raise ValueError('GPU sharded EMA needs replicated parameters (ZeRO-0/1/2); ZeRO-3 is not supported')
        self.decay = float(decay)
        self.rank, self.count = _world()
        unwrapped = accelerator.unwrap_model(model)
        self.params = {}
        for name, p in unwrapped.named_parameters():
            if not p.requires_grad:
                continue
            key = name[len(remove_prefix):] if remove_prefix and name.startswith(remove_prefix) else name
            if key in self.params:
                raise ValueError(f'duplicate EMA key {key}')
            if not p.is_contiguous():
                raise ValueError(f'non-contiguous parameter {key}')
            self.params[key] = p
        if not self.params:
            raise ValueError('no trainable parameters')
        self.device = next(iter(self.params.values())).device
        if self.device.type != 'cuda':
            raise ValueError('GPU sharded EMA needs CUDA parameters')
        self.updates = 0

    @torch.no_grad()
    def setup(self, path=None):
        """Seed the local shard from an EMA file (resume) or from the current parameters (fresh). Collective."""
        error = digest = None
        try:
            if path:
                self.schema, data_start, self.metadata = schema_from_file(path)
            else:
                self.schema = [(k, list(p.shape)) for k, p in sorted(self.params.items())]
                self.metadata = {}
            shapes = dict(self.schema)
            missing = [k for k, p in self.params.items() if shapes.get(k) != list(p.shape)]
            if missing:
                raise ValueError(f'EMA keys/shapes differ from the model: {missing[:5]}')
            lo, hi, self.parts = _portions(self.schema, self.rank, self.count)
            self.shadow = torch.empty(hi - lo, device=self.device, dtype=torch.float32)
            if path:
                with open(path, 'rb') as f:
                    f.seek(data_start + 4 * lo)
                    data = bytearray(f.read(4 * (hi - lo)))
                if len(data) != 4 * (hi - lo):
                    raise ValueError('short EMA shard read')
                if hi > lo:
                    self.shadow.copy_(torch.frombuffer(data, dtype=torch.float32))
            else:
                for name, a, b, x, y in self.parts:
                    self.shadow[x:y].copy_(self.params[name].detach().view(-1)[a:b])
            if not _all_finite(self.shadow):
                raise ValueError('non-finite initial EMA')
            self.targets, self.sources = [], []
            for name, a, b, x, y in self.parts:
                if name in self.params:   # tensors of the file the model does not train are carried as they are
                    self.targets.append(self.shadow[x:y])
                    self.sources.append((self.params[name], a, b))
            digest = hashlib.sha256(json.dumps([self.schema, sorted(self.params), self.decay]).encode()).hexdigest()
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        _collective_error(error)
        digests = [None] * self.count
        if dist.is_initialized():
            dist.all_gather_object(digests, digest)
        else:
            digests = [digest]
        if len(set(digests)) != 1:
            raise RuntimeError('ranks disagree on the EMA layout')
        self.total = sum(math.prod(s) for _, s in self.schema)
        return dict(rank=self.rank, ranks=self.count, shard_bytes=self.shadow.numel() * 4, resumed_from=path)

    @torch.no_grad()
    def update(self):
        """One EMA step on the local shard (no communication). Call on every rank after the optimizer step."""
        if self.targets:
            # Re-read each parameter's current storage: the optimizer may swap it.
            values = [p.detach().view(-1)[a:b].float() for p, a, b in self.sources]
            torch._foreach_mul_(self.targets, self.decay)
            torch._foreach_add_(self.targets, values, alpha=1.0 - self.decay)
        self.updates += 1

    def save(self, target, metadata=None):
        """Write the full EMA as one FP32 safetensors file at ``target``. Collective; returns the path on rank 0."""
        target = Path(target)
        token = [uuid.uuid4().hex if self.rank == 0 else None]
        if dist.is_initialized():
            dist.broadcast_object_list(token, src=0)
        scratch = target.parent / '.ema-shards' / f'{target.stem}-{token[0]}'
        error = None
        try:
            scratch.mkdir(parents=True, exist_ok=True)
            cpu = self.shadow.detach().cpu()
            if not _all_finite(cpu):
                raise ValueError('non-finite EMA at save')
            with (scratch / f'{self.rank}.bin').open('wb') as f:
                f.write(cpu.numpy().tobytes())
                f.flush()
                os.fsync(f.fileno())
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        _collective_error(error)
        error = None
        if self.rank == 0:
            temp = target.parent / f'.{target.name}.{token[0]}.tmp'
            try:
                header, offset = {}, 0
                for name, shape in self.schema:
                    n = math.prod(shape) * 4
                    header[name] = dict(dtype='F32', shape=shape, data_offsets=[offset, offset + n])
                    offset += n
                meta = {k: v for k, v in dict(self.metadata).items() if k != 'format'}
                meta.update(metadata or {})
                header['__metadata__'] = dict(meta, format='pt')
                raw = json.dumps(header, separators=(',', ':')).encode()
                raw += b' ' * ((-len(raw)) % 8)
                with temp.open('wb') as f:
                    f.write(struct.pack('<Q', len(raw)))
                    f.write(raw)
                    for rank in range(self.count):
                        lo, hi = _bounds(self.total, rank, self.count)
                        part = scratch / f'{rank}.bin'
                        if part.stat().st_size != 4 * (hi - lo):
                            raise ValueError(f'invalid shard size from rank {rank}')
                        with part.open('rb') as src:
                            shutil.copyfileobj(src, f, 8 << 20)
                    f.flush()
                    os.fsync(f.fileno())
                schema_from_file(temp)
                os.replace(temp, target)
                shutil.rmtree(scratch)
            except Exception as exc:  # noqa: BLE001
                error = repr(exc)
                temp.unlink(missing_ok=True)
        _collective_error(error)
        return str(target) if self.rank == 0 else None
