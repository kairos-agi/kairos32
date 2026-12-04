"""Filesystem-locked work stealing, preserving original shard result ownership."""
import fcntl
import json
import os
import time
import uuid
from pathlib import Path


def claim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def barrier(out, index, count, timeout=2400):
    """Require every owner to opt in; never steal from a legacy running shard."""
    own = claim(out / 'throughput-ready.lock')
    if own is None:
        raise RuntimeError('Another throughput scheduler owns this shard')
    token = uuid.uuid4().hex
    own.seek(0); own.truncate(); own.write(token); own.flush()
    peers = [Path(str(out).replace(f'-shard{index}of{count}', f'-shard{i}of{count}'))
             for i in range(count)]
    if len(set(peers)) != count:
        own.close()
        raise ValueError('Cannot resolve unique original shard directories')
    deadline = time.monotonic() + timeout
    try:
        while True:
            ready = 0
            tokens = {}
            for peer in peers:
                if not (peer / 'manifest.json').exists():
                    continue
                lock = claim(peer / 'throughput-ready.lock')
                if lock is None:
                    token_value = (peer / 'throughput-ready.lock').read_text()
                    if token_value:
                        ready += 1
                        tokens[str(peer)] = token_value
                else:
                    lock.close()
            if ready == count:
                arrival = out / 'throughput-arrived.json'
                temp = arrival.with_suffix('.tmp')
                temp.write_text(json.dumps(tokens)); temp.replace(arrival)
                while True:
                    acknowledged = 0
                    for peer in peers:
                        try:
                            data = json.loads((peer / 'throughput-arrived.json').read_text())
                            acknowledged += data.get(str(out)) == token
                        except (OSError, ValueError):
                            pass
                    if acknowledged == count:
                        return own, peers
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Not all throughput owners acknowledged startup')
                    time.sleep(1)
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Throughput startup requires ALL {count} upgraded nodes; ready={ready}')
            time.sleep(2)
    except BaseException:
        own.close()
        raise


def candidates(peers, index, checkpoint, validate):
    """Own longest jobs first, then rotated peers. Job locks arbitrate stealing."""
    from evaluation.frame31_balanced import cost, COST_PATH
    costs = json.loads(COST_PATH.read_text())
    own_manifest = json.loads((peers[index] / 'manifest.json').read_text())
    immutable = ('checkpoint', 'checkpoint_receipt', 'normalization_identity',
                 'evaluation_code_sha256', 'inactive_slot_mode', 'evaluation_protocol',
                 'semantic_contract_sha256', 'prompt_contract', 'shard_count')
    groups = []
    for offset in range(len(peers)):
        peer = peers[(index + offset) % len(peers)]
        manifest = json.loads((peer / 'manifest.json').read_text())
        if any(manifest.get(k) != own_manifest.get(k) for k in immutable):
            raise ValueError(f'Incompatible shard manifest: {peer}')
        pending = set(json.loads((peer / 'throughput-pending.json').read_text()))
        jobs = sorted((j for j in manifest['jobs'] if j['benchmark']+'/'+j['key'] in pending), key=lambda j: (-cost(j, costs), j['key']))
        groups.extend((peer, j) for j in jobs)
    return groups
