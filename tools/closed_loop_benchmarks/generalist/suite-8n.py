"""Use the validated scheduler with 7 static shards; rank zero runs RC50."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import robotwin_tail_chunks as chunks
from evaluation import watch_throughput as watch

BENCHMARKS = ('libero', 'libero_plus', 'robotwin')
WINDOWS = dict(libero=(36, 16), libero_plus=(36, 16), robotwin=(64, 40))


def audit_plan():
    checkpoint = Path(os.environ['KAIROS_CHECKPOINT'])
    opts = SimpleNamespace(benchmarks=BENCHMARKS, training_root=Path(os.environ['KAIROS_TRAINING_ROOT']),
                           short_window_protocol=True, robocasa50_posefix=False,
                           robocasa_aligned=True, debug_jobs_per_benchmark=0)
    partition = watch.shard_jobs
    watch.shard_jobs = lambda queue, count, index: queue
    queue = watch.build_queue(checkpoint, opts)
    assert len({(j['benchmark'], j['key']) for j in queue}) == len(queue)
    assert set(j['benchmark'] for j in queue) == set(BENCHMARKS)
    seeds = chunks.load_seed_manifest()
    observed = defaultdict(dict)
    totals = Counter()
    for j in queue:
        b, a = j['benchmark'], j['args']
        assert (int(a[a.index('--horizon')+1]), int(a[a.index('--execute-steps')+1])) == WINDOWS[b]
        totals[b] += j['episodes']
        if b == 'robotwin':
            assert j['seed_manifest_sha256'] == seeds['sha256']
            for offset, seed in enumerate(j['episode_seeds'], j['episode_index_start']):
                assert offset not in observed[j['parent_key']]
                observed[j['parent_key']][offset] = seed
    assert {k:[cases[n] for n in range(100)] for k,cases in observed.items()} == seeds['seeds']
    assert totals == {'libero':2000, 'libero_plus':10030, 'robotwin':10000}, totals
    # The installed partition function is deterministic and uses the original measured costs.
    bins = [partition(queue, 7, r) for r in range(7)]
    assert Counter((j['benchmark'],j['key']) for part in bins for j in part) == Counter((j['benchmark'],j['key']) for j in queue)
    receipt = dict(checkpoint=str(checkpoint), benchmark_episodes=dict(totals), windows=WINDOWS,
                   robotwin_seed_manifest=seeds['sha256'],
                   shards=[dict(rank=r+1, jobs=len(part), episodes=sum(j['episodes'] for j in part),
                                plan_sha256=hashlib.sha256(json.dumps(part,sort_keys=True).encode()).hexdigest())
                           for r,part in enumerate(bins)])
    (Path(os.environ['KAIROS_NODE_TMP'])/'suite-plan-8n.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    assert os.environ['KAIROS_EVAL_SHARD_COUNT'] == '7' or (os.environ.get('KAIROS_FINAL_ONLY') in (*BENCHMARKS, 'robocasa50') and os.environ['KAIROS_EVAL_SHARD_COUNT'] == '1')
    quick = ('--debug-jobs-per-benchmark' in sys.argv and
             int(sys.argv[sys.argv.index('--debug-jobs-per-benchmark')+1]) > 0)
    if not quick:
        chunks.install(watch, 4)
    if sys.argv[1:] == ['--audit-plan']:
        audit_plan()
    else:
        watch.main()
