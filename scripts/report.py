"""Verify and aggregate one complete evaluation. Point --results at one execution."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / 'tools/closed_loop_benchmarks'
FULL = {'libero': {'all': 2000}, 'libero_plus': {'all': 10030},
        'robotwin': {'clean': 5000, 'randomized': 5000}, 'robocasa50': {'all': 1200}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def aggregate(markers, benchmark, quick):
    groups, seen, indices = {}, set(), set()
    identity = None
    for path in markers:
        marker = json.loads(path.read_text()); mp = path.with_name('manifest.json')
        require(digest(mp) == marker['manifest_sha256'], f'Changed manifest: {mp}')
        manifest = json.loads(mp.read_text()); jobs = manifest.pop('jobs')
        idx = manifest.pop('shard_index'); count = manifest['shard_count']
        require((idx,count) == (marker['shard_index'],marker['shard_count']) and idx not in indices, 'Duplicate or inconsistent shard')
        indices.add(idx)
        require(all(marker[k] == manifest[k] for k in ('checkpoint','evaluation_protocol')), 'Marker identity differs')
        run_group = re.sub(r'-shard[0-9]+of[0-9]+(?=-|/|$)', '-shards', str(path.parent))
        current = (manifest,run_group)
        require(identity in (None,current), 'Multiple executions; narrow --results or --run-tag')
        identity = current
        local_n = local_s = 0
        for job in jobs:
            if job['benchmark'] != benchmark: continue
            key = job['key']; require(key not in seen and Path(key).name == key, 'Duplicate or invalid job: '+key); seen.add(key)
            row = json.loads((path.parent / benchmark / (key+'.jsonl')).read_text())
            require(all(row[k] == manifest[k] for k in ('checkpoint','evaluation_protocol')) and row['benchmark'] == benchmark, 'Job identity differs: '+key)
            require(row.get('numerical_execution') == manifest.get('checkpoint_receipt', {}).get('numerical_execution'),
                    'Numerical execution identity differs: '+key)
            if benchmark == 'robotwin':
                config=job['args'][job['args'].index('--task-config')+1]; require(row['task_config']==config, 'Wrong task config')
                group={'demo_clean':'clean','demo_randomized':'randomized'}[config]
                n, wins=row['episodes'],row['successes']
            else:
                require(type(row['success']) is bool or (type(row['success']) is int and row['success'] in (0,1)), 'Invalid success')
                group,n,wins='all',1,int(row['success'])
            require(type(n) is int and type(wins) is int and n==job['episodes'] and 0<=wins<=n,'Invalid episode counts: '+key)
            g=groups.setdefault(group,dict(jobs=0,episodes=0,successes=0)); g['jobs']+=1; g['episodes']+=n; g['successes']+=wins
            local_n+=n; local_s+=wins
        total=marker['benchmarks'].get(benchmark,{'episodes':0,'successes':0})
        require((local_n,local_s)==(total['episodes'],total['successes']), 'Marker totals disagree with jobs')
    require(indices==set(range(count)), 'Missing shards')
    if quick: require(len(seen)==quick, 'Incorrect quick job count')
    else: require({k:g['episodes'] for k,g in groups.items()}==FULL[benchmark], 'Incomplete full evaluation')
    return groups


def rc50(path):
    report=json.loads(path.read_text()); ep=path.with_name('episodes.jsonl'); ref=BENCH/'generalist/rc50/experiment.json'
    preflight_path=path.with_name('cpu-preflight.json')
    require(report.get('preflight_sha256')==digest(preflight_path), 'RC50 preflight receipt changed')
    preflight=json.loads(preflight_path.read_text())
    require(report.get('numerical_execution')==preflight['checkpoint_receipt']['numerical_execution'], 'RC50 numerical execution identity differs')
    require(report['status']=='final' and report['episodes_sha256']==digest(ep) and report['protocol_sha256']==digest(ref), 'Invalid RC50 final receipt')
    reference=json.loads(ref.read_text()); tasks=reference['tasks']
    require(report['evaluation_code_sha256']==digest(BENCH/'deployment-g32.json') and all(report[k]==0 for k in ('undecodable_videos','bad_policy_inputs','flagged_videos')), 'Unverified RC50 runtime or video audit')
    require(report['normalization_sha256']==reference['adapter_sha256']['actionnorm_0p85pct.json'] and re.fullmatch('[0-9a-f]{64}',report['checkpoint_sha256']), 'Invalid RC50 model receipt')
    expected={(t,l,e) for t in tasks for l in range(5) for e in range(10)}; counts=dict.fromkeys(tasks,0)
    for line in ep.read_text().splitlines():
        r=json.loads(line); key=(r['task'],r['lane'],r['episode']); expected.remove(key)
        init=r['init']; lane,episode=key[1:]
        require(init['lane']==lane and init['episode']==episode and init['constructor_seed']==42+lane and init['seed']==(42+lane)*100000+episode-1 and re.fullmatch('[0-9a-f]{64}',init['init_sha256']), 'Invalid RC50 init receipt')
        require(type(r['success']) is bool,'Invalid RC50 outcome'); counts[key[0]]+=r['success']
    require(not expected and counts==report['per_task'] and sum(counts.values())==report['success'] and report['episodes']==1200,'Invalid RC50 totals')
    return {'all':dict(jobs=1200,episodes=1200,successes=sum(counts.values()))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--run-tag')
    ap.add_argument('--since', type=float, default=0)
    ap.add_argument('--quick', type=int, default=0)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--expected', type=Path)
    a = ap.parse_args()
    if a.benchmark=='robocasa50' and a.quick==1:
        runs=[p for p in a.results.rglob('reference-case.json') if p.stat().st_mtime>=a.since and (not a.run_tag or a.run_tag in p.parts)]
        require(len(runs)==1,'Expected exactly one RLDX reference case receipt')
        row=json.loads(runs[0].read_text()); require(row['mode']=='rldx-reference-1' and type(row['success']) is bool,'Invalid reference case receipt')
        a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps(row,indent=2)+'\n');print(a.output.read_text());return
    marker = ('final.json' if a.benchmark=='robocasa50' and not a.quick else ('debug-complete.json' if a.quick else 'complete.json'))
    runs = [p for p in a.results.rglob(marker) if p.stat().st_mtime >= a.since and (not a.run_tag or a.run_tag in str(p.parent))]
    if a.benchmark=='robocasa50' and not a.quick:
        require(not a.quick and len(runs)==1, 'Select exactly one full RC50 run'); groups=rc50(runs[0])
    else:
        runs=[p for p in runs if a.benchmark in json.loads(p.read_text())['benchmarks']]
        require(runs,'No completion markers for this execution'); groups=aggregate(runs,a.benchmark,a.quick)
    for g in groups.values(): g['success_rate']=round(100*g['successes']/g['episodes'],2)
    out=dict(benchmark=a.benchmark,mode=f'quick-{a.quick}' if a.quick else 'full',groups=groups,
             results_dirs=[str(p.parent) for p in sorted(runs)],finished=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(max(p.stat().st_mtime for p in runs))))
    comparison = dict(status='reference_unavailable', passed=None,
                      reason='No reference result is published for this mode.')
    if a.expected and a.expected.is_file():
        ref = json.loads(a.expected.read_text()).get(out['mode'])
        # Legacy releases used a TODO string for full runs. Missing references are not passes.
        if isinstance(ref, dict) and isinstance(ref.get('groups'), dict):
            comparison.update(status='not_evaluated', reference=ref['groups'],
                reason='Reference rates are descriptive; no acceptance threshold or per-job reference manifest is published.')
            comparison['group_counts_match'] = (
                set(out['groups']) == set(ref['groups']) and all(
                    out['groups'][key]['episodes'] == group.get('episodes')
                    for key, group in ref['groups'].items()))
    out['comparison_with_expected'] = comparison
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + '\n')
    print(f"\n{a.benchmark} ({out['mode']}): " + ', '.join(
        f"{k} {g['success_rate']}% ({g['successes']}/{g['episodes']})" for k, g in out['groups'].items()))
    if 'reference' in comparison:
        print('reference: ' + ', '.join(
            f"{k} {g['success_rate']}% ({g['successes']}/{g['episodes']})"
            for k, g in comparison['reference'].items()))
    print('Result acceptance: NOT EVALUATED — ' + comparison['reason'])
    print(f'written {a.output}')


if __name__ == '__main__':
    main()
