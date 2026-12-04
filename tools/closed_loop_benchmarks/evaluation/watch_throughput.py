"""Checkpoint-isolated multi-GPU evaluation and EMA discovery."""
from evaluation.task_inventory import load_inventory
import argparse, fcntl, hashlib, json, os, re, signal, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from urllib.request import build_opener, ProxyHandler
from evaluation.egl_devices import preflight
from evaluation.full_suite import jobs
from evaluation.full_suite import ROOT
from evaluation.semantics import run_semantics, semantic_identity, health_semantics
from evaluation.g32_runtime import (EVALUATION_PROTOCOL, PROMPT_CONTRACT,
    assert_health_contract, checkpoint_receipt, write_manifest,
    validate_deployment, evaluation_code_identity, expected_model_snapshot)

DEFAULT_BENCHMARKS = ('libero', 'libero_plus', 'robocasa50', 'robotwin')


def checkpoint_priority(path):
    """Training step wins over copy/mtime order; EMA wins ties at one step."""
    match=re.fullmatch(r'step-(\d+)(-ema)?\.safetensors',path.name)
    return (int(match[1]) if match else -1,
            bool(match and match[2]),path.stat().st_mtime_ns,str(path))


def newest_first(paths):
    return sorted(paths,key=checkpoint_priority,reverse=True)


def health(url, checkpoint):
    with build_opener(ProxyHandler({})).open(url+'/health', timeout=10) as response:
        payload=json.load(response)
    assert_health_contract(payload, checkpoint)
    required = {'libero','libero_plus','robocasa50','robotwin'}
    missing = required - set(payload.get('benchmarks', []))
    if missing:
        raise RuntimeError('Server missing required benchmarks; restart old service: ' + ', '.join(sorted(missing)))
    if payload.get('inactive_slot_mode', 'legacy') != os.environ.get('KAIROS_INACTIVE_SLOT_MODE', 'legacy'):
        raise RuntimeError('Server inactive-slot mode mismatch')
    expected_codenoise = os.environ.get('KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE', '0') != '1'
    if payload.get('latent_action_codenoise') is not expected_codenoise:
        raise RuntimeError('Server latent-action co-denoise mode mismatch')
    return payload


def inventory():
    items = jobs()
    # Interleave benchmarks so all adapters make progress early.
    groups = {b: iter([j for j in items if j['benchmark']==b]) for b in sorted({j['benchmark'] for j in items})}
    queue=[]
    while groups:
        for b in list(groups):
            item=next(groups[b],None)
            if item is None: del groups[b]
            else: queue.append(item)
    keys=[(j['benchmark'],j['key']) for j in queue]
    if len(keys)!=len(set(keys)) or set(j['benchmark'] for j in queue)!={'libero','libero_plus','robocasa50','robotwin'}:
        raise ValueError('Full four-benchmark queue has duplicates or missing benchmarks')
    return queue


def short_window_job(job):
    args=list(job['args'])
    # Preserve trained prediction horizons; only execution lengths follow this evaluation protocol.
    horizon = 64 if job['benchmark']=='robotwin' else 36
    execute = {'libero':16,'libero_plus':16,'robocasa50':24,'robotwin':40}.get(job['benchmark'])
    if execute is None: raise ValueError('Unexpected benchmark in requested evaluation: '+job['benchmark'])
    options=[('--horizon',horizon),('--execute-steps',execute)]
    for flag,value in options:
        if flag in args:args[args.index(flag)+1]=str(value)
        else:args.extend([flag,str(value)])
    return dict(job,args=args)


def shard_jobs(queue, shard_count, shard_index):
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError('Invalid evaluation shard configuration')
    if shard_count == 1:
        return queue
    bins=[[] for _ in range(shard_count)]
    loads=[0]*shard_count
    # Balance rollout counts because RoboTwin jobs can represent many episodes.
    for original,job in sorted(enumerate(queue),key=lambda pair:(-pair[1]['episodes'],pair[0])):
        slot=min(range(shard_count),key=lambda i:(loads[i],i))
        bins[slot].append((original,job));loads[slot]+=job['episodes']
    # Restore benchmark interleaving after balancing; long RoboTwin jobs must
    # not hide progress in all other benchmarks until their entire block ends.
    return [job for _,job in sorted(bins[shard_index])]


def gripper_protocol_job(job, checkpoint=None, *, semantic_sha=None):
    if semantic_sha is None:semantic_sha=semantic_identity(checkpoint)
    if not semantic_sha or semantic_sha=='legacy':
        raise ValueError('G32 evaluation requires its frozen UAS semantic contract')
    job=dict(job,semantic_contract_sha256=semantic_sha,
             evaluation_protocol=EVALUATION_PROTOCOL,prompt_contract=PROMPT_CONTRACT)
    if job['benchmark'] in ('libero','libero_plus'):
        args=list(job.get('args',[]))
        expected='openness_0_closed_1_open'
        if '--gripper-contract' in args:
            if args[args.index('--gripper-contract')+1]!=expected:
                raise ValueError('G32 LIBERO gripper must use UAS openness')
        else:args.extend(['--gripper-contract',expected])
        job=dict(job,args=args,runner=job['benchmark'])
    if job['benchmark']=='robotwin':
        job=dict(job,runner='robotwin_seedfix')
    return job


def result_tag_for_checkpoint(result_tag, checkpoint):
    identity=semantic_identity(checkpoint)
    if identity=='legacy':raise ValueError('Legacy result reuse is forbidden')
    return '-'.join(filter(None,[EVALUATION_PROTOCOL,result_tag,
        identity[:12]]))


def valid(path, job, checkpoint):
    if not path.exists(): return False
    rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    assert len(rows)==1 and rows[0]['checkpoint']==str(checkpoint), f'Invalid result {path}'
    row=rows[0]
    assert row.get('denoising_steps')==5, f'Wrong denoising steps: {path}'
    expected_codenoise = os.environ.get('KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE', '0') != '1'
    assert row.get('latent_action_codenoise', True) is expected_codenoise, f'Wrong latent-action co-denoise mode: {path}'
    assert row.get('evaluation_protocol')==EVALUATION_PROTOCOL, f'Wrong G32 result protocol: {path}'
    assert row.get('prompt_contract')==PROMPT_CONTRACT, f'Wrong embodiment prompt protocol: {path}'
    for field in ('normalization_identity','model_snapshot_sha256','numerical_execution'):
        if field in job:assert row.get(field)==job[field], f'Wrong G32 result {field}: {path}'
    if 'model_snapshot_sha256' in job:
        from evaluation.semantics import HEAD_ROUTES, HEADS
        model=row.get('model_contract',{})
        assert model.get('benchmark_head_routes') == HEAD_ROUTES
        assert model.get('benchmark_heads') == list(HEADS)
        assert model.get('uas_input_mask') is True
        assert row.get('inactive_slot_mode') == 'uas_input_mask_v1'
        assert model.get('strict_load') is True and model.get('method')=='g32_simple_wam_mutual', f'Wrong G32 model: {path}'
    if 'semantic_contract_sha256' in job:
        assert row.get('semantic_contract_sha256')==job['semantic_contract_sha256'], f'Wrong training semantic contract: {path}'
        if job['benchmark'] in ('libero','libero_plus'):
            assert row.get('gripper_contract')=='openness_0_closed_1_open', f'Wrong UAS LIBERO gripper: {path}'
            assert row.get('simulator_gripper_contract')=='native_signed', f'Wrong simulator gripper: {path}'
            assert row.get('action_contract')=='libero_wholebody_chunk_anchor_v2_osc_scaled', f'Wrong LIBERO action semantics: {path}'
    if job.get('runner') == 'libero_gripfix':
        assert row.get('gripper_contract') == 'published_open01_v1', f'Pre-fix LIBERO result cannot be reused: {path}'
    if job.get('runner')=='robotwin_chunk' and job.get('episodes')==1:
        from generalist.robotwin_tail_chunks import chunk_valid
        chunk_valid(row,job)
    if job.get('runner') == 'robotwin_seedfix':
        assert row.get('episode_noise_contract') == 'reset_per_episode_v1', f'Old RoboTwin noise protocol: {path}'
        assert row.get('episode_randomness_contract') == 'python_scene_and_instruction_seed_v1', f'Old RoboTwin instruction RNG protocol: {path}'
    if job.get('runner') == 'robocasa50_aligned':
        assert row.get('alignment_version')=='robocasa_alignment_v4', f'Pre-fix result cannot be reused: {path}'
    assert row['benchmark']==job['benchmark']
    opts=dict(zip(job['args'][::2],job['args'][1::2]))
    for flag,field in [('--horizon','horizon'),('--execute-steps','execute_steps')]:
        if flag in opts:assert row.get(field)==int(opts[flag]), f'Protocol mismatch: {path} {field}'
    if job['benchmark']=='robotwin':
        rejected = row.get('rejected_scene_seeds', [])
        frozen = row.get('frozen_scene_seeds')
        if frozen is not None:
            expected = json.loads(Path(os.environ['KAIROS_ROBOTWIN_SEED_MANIFEST']).read_text())[job['key']]
            assert frozen == expected and len(frozen) == job['episodes']
            rejected_seeds = {seed for seed, reason in rejected}
            assert len(rejected_seeds) == len(rejected) and rejected_seeds <= set(frozen)
            assert row['evaluated_scene_seeds'] == [seed for seed in frozen if seed not in rejected_seeds]
        assert row['episodes']+len(rejected)==job['episodes'] and row['task_config']==opts['--task-config']
        assert 0 <= row['successes'] <= row['episodes']
    else:
        assert row['episode']==int(opts['--episode-offset']) and row['policy_calls']>0
    return True


def prepare_pending(out, queue, checkpoint, retry_incomplete=False):
    """Called only with the checkpoint lock held; preserve failed attempts."""
    pending=[]
    archive=out/'retry-history'/str(time.time_ns())
    for job in queue:
        folder=out/job['benchmark'];folder.mkdir(exist_ok=True)
        path=folder/(job['key']+'.jsonl')
        # Protocol mismatches remain fatal; never mix incompatible results.
        if valid(path,job,checkpoint):continue
        artifacts=[path.with_suffix('.failed.json'),path.with_suffix('.partial')]
        artifacts=[p for p in artifacts if p.exists()]
        if artifacts and not retry_incomplete:
            raise RuntimeError(f'Unfinished attempt requires inspection: {artifacts}')
        for source in artifacts:
            target=archive/job['benchmark']/source.name
            target.parent.mkdir(parents=True,exist_ok=True)
            source.replace(target)
        pending.append(job)
    return pending


def build_queue(checkpoint, args):
    from evaluation.numerics import requested_identity
    from evaluation.normalization import normalization_identity
    semantic_sha=semantic_identity(checkpoint)
    selected=set(args.benchmarks or DEFAULT_BENCHMARKS)
    queue=[gripper_protocol_job(j,semantic_sha=semantic_sha) for j in inventory()]
    queue=[j for j in queue if j['benchmark'] in selected]
    if {j['benchmark'] for j in queue} != selected:
        raise ValueError('Requested benchmark queue is empty or incomplete: '+','.join(sorted(selected)))
    binding=dict(numerical_execution=requested_identity(),
        normalization_identity=normalization_identity(checkpoint),
        model_snapshot_sha256=expected_model_snapshot(str(args.training_root)))
    queue=[dict(job,**binding) for job in queue]
    if args.short_window_protocol:queue=[short_window_job(j) for j in queue]
    shard_count = int(os.environ.get('KAIROS_EVAL_SHARD_COUNT', '1'))
    shard_index = int(os.environ.get('KAIROS_EVAL_SHARD_INDEX', '0'))
    if os.environ.get('KAIROS_ALIGNMENT_SUBSET'):
        keys={tuple(k) for k in json.loads(Path(os.environ['KAIROS_ALIGNMENT_SUBSET']).read_text())}
        queue=[j for j in queue if (j['benchmark'],j['key']) in keys]
        if len(queue)!=len(keys):raise RuntimeError('Alignment keys missing')
    queue=shard_jobs(queue,shard_count,shard_index)
    if args.robocasa50_posefix:
        queue=[dict(j,runner="robocasa50_posefix") if j["benchmark"]=="robocasa50" else j for j in queue]
    if args.robocasa_aligned:
        queue=[dict(j,runner=j['benchmark']+'_aligned') if j['benchmark'] == 'robocasa50' else j for j in queue]
    if args.debug_jobs_per_benchmark:
        counts={}; selected=[]
        for job in queue:
            b=job['benchmark']; counts[b]=counts.get(b,0)+1
            if counts[b]<=args.debug_jobs_per_benchmark:
                if b=='robotwin':
                    job=dict(job,args=list(job['args']),episodes=1)
                    if args.debug_jobs_per_benchmark==1:
                        from generalist.robotwin_tail_chunks import expand_robotwin_jobs
                        parent=dict(job,episodes=100)
                        job=expand_robotwin_jobs([parent],chunk_size=1)[0]
                    else: job['args'][job['args'].index('--episodes')+1]='1'
                selected.append(job)
        queue=selected
    return queue


def evaluate(checkpoint, args):
    from evaluation.normalization import normalization_identity
    stats_identity = normalization_identity(checkpoint)
    profile=os.environ.get('KAIROS_EVAL_PROFILE')
    if profile!='all_data' or stats_identity=='legacy':raise ValueError('G32 requires all_data with frozen normalization')
    ckpt_receipt=checkpoint_receipt(checkpoint)
    identity=hashlib.sha256(str(checkpoint).encode()).hexdigest()[:12]
    semantics=run_semantics(checkpoint)
    if semantics and not args.robocasa_aligned:
        raise ValueError('V4 evaluation requires the aligned RoboCasa controllers')
    out=ROOT/'env/results/auto'/f'{checkpoint.stem}-{identity}'
    result_tag=result_tag_for_checkpoint(args.result_tag,checkpoint)
    if result_tag: out=out/result_tag
    if args.debug_jobs_per_benchmark:
        out=out/f'debug-{args.debug_jobs_per_benchmark}'
    out.mkdir(parents=True,exist_ok=True)
    semantic_sha=semantic_identity(checkpoint)
    shard_count=int(os.environ.get('KAIROS_EVAL_SHARD_COUNT','1'))
    shard_index=int(os.environ.get('KAIROS_EVAL_SHARD_INDEX','0'))
    queue=build_queue(checkpoint,args)
    manifest=dict(checkpoint=str(checkpoint),normalization_identity=stats_identity,size=checkpoint.stat().st_size,
                  mtime_ns=checkpoint.stat().st_mtime_ns,jobs=queue,
                  checkpoint_receipt=ckpt_receipt,
                  evaluation_code_sha256=evaluation_code_identity(ROOT),
                  shard_index=shard_index,shard_count=shard_count,
                  prompt_contract=PROMPT_CONTRACT)
    if semantics:manifest['semantic_contract_sha256']=semantic_sha
    manifest.update(evaluation_protocol=EVALUATION_PROTOCOL,denoising_steps=5,
                    inactive_slot_mode=os.environ.get('KAIROS_INACTIVE_SLOT_MODE', 'legacy'),
                    latent_action_codenoise=os.environ.get('KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE', '0') != '1')
    mp=out/'manifest.json'
    write_manifest(mp, manifest)
    if args.plan:
        print(json.dumps(dict(output=str(out),jobs=len(queue),episodes=sum(j['episodes'] for j in queue),gpus=args.gpus)))
        return
    services=[]; logs=[]; ready_lock=None
    def status(phase, **details):
        payload=dict(phase=phase, time=time.time(), host=os.uname().nodename,
                     shard=shard_index, pid=os.getpid(), **details)
        target=out/'throughput-status.json'
        temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(payload));temp.replace(target)
        print(json.dumps(payload),flush=True)
    try:
        status('loading_services', gpus=args.gpus)
        for i,gpu in enumerate(args.gpus):
            url=f'http://127.0.0.1:{args.port+i}'
            # Never kill or replace an occupied unrelated service.
            import socket
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1',args.port+i))==0:
                    health(url,checkpoint); services.append((None,url,gpu)); continue
            env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=gpu,KAIROS_CHECKPOINT=str(checkpoint),KAIROS_SERVER_PORT=str(args.port+i),KAIROS_TRAINING_ROOT=str(args.training_root))
            log=(out/f'server-{gpu}.log').open('a'); logs.append(log)
            p=subprocess.Popen(['bash','scripts/serve_policy_g32.sh'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            services.append((p,url,gpu))
        deadline=time.monotonic()+args.ready_timeout
        for p,url,gpu in services:
            while True:
                if p and p.poll() is not None: raise RuntimeError(f'Service GPU {gpu} exited {p.returncode}')
                try: health(url,checkpoint); break
                except OSError:
                    if time.monotonic()>deadline: raise TimeoutError('Service readiness timeout')
                    time.sleep(2)
        from evaluation.shared_queue import claim as task_claim
        # A child inherits its task lock. Refuse to archive partial output while
        # an orphan from a previous scheduler is still executing.
        for job in queue:
            lease=task_claim(out/'task-locks'/job['benchmark']/(job['key']+'.lock'))
            if lease is None:raise RuntimeError('Previous evaluation child is still active; stop old job before restart')
            lease.close()
        pending=prepare_pending(out,queue,checkpoint,args.retry_incomplete)
        (out/f'throughput-execution-{time.time_ns()}.json').write_text(json.dumps({
            'scheduler':('independent_balanced_shards_v2' if os.environ.get('KAIROS_EVAL_DISABLE_POOL_BARRIER') == '1' else 'shared_job_locks_v1'),'workers_per_gpu':args.workers_per_gpu,
            'persistent_simulators':False,'shard':shard_index,'host':os.uname().nodename,
            'time':time.time(),'files':{name:hashlib.sha256((ROOT/'evaluation'/name).read_bytes()).hexdigest()
                for name in ('watch_throughput.py','shared_queue.py')}},indent=2))
        def run(job,slot, destination=out, lease=None):
            _,url,gpu=services[slot%len(services)]
            folder=destination/job['benchmark'];folder.mkdir(exist_ok=True);path=folder/(job['key']+'.jsonl')
            partial=folder/(job['key']+'.partial')
            if partial.exists():
                raise RuntimeError(f'Unfinished attempt requires inspection: {partial}')
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=args.egl_map[gpu],KAIROS_POLICY_TIMEOUT=str(args.policy_timeout),OMP_NUM_THREADS=str(args.cpu_threads),OPENBLAS_NUM_THREADS=str(args.cpu_threads),MKL_NUM_THREADS=str(args.cpu_threads))
            log_path=folder/(job['key']+'.log')
            start=time.time()
            runner=job.get('runner',job['benchmark'])
            with log_path.open('a') as log:
                proc=subprocess.run(['bash',f"scripts/eval_{runner}.sh",*job['args'],'--url',url,'--output',str(partial)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                    pass_fds=(lease.fileno(),) if lease else ())
            returncode=proc.returncode
            ok=returncode==0 and valid(partial,job,checkpoint)
            if ok: partial.replace(path)
            event=dict(owner=str(destination),executor_shard=shard_index,key=job['key'],benchmark=job['benchmark'],gpu=gpu,url=url,returncode=returncode,seconds=time.time()-start,ok=ok)
            if not ok:path.with_suffix('.failed.json').write_text(json.dumps(event))
            return event
        pending_file=out/'throughput-pending.json'
        pending_tmp=pending_file.with_suffix('.tmp')
        pending_tmp.write_text(json.dumps([j['benchmark']+'/'+j['key'] for j in pending]))
        pending_tmp.replace(pending_file)
        from evaluation.shared_queue import barrier, candidates, claim
        import threading
        if args.debug_jobs_per_benchmark or shard_count == 1:
            peers=[out]
            work=[(out,j) for j in pending]
        elif os.environ.get('KAIROS_EVAL_DISABLE_POOL_BARRIER') == '1':
            # On some shared filesystems cross-node flock visibility is not
            # reliable. Each cost-balanced shard can make progress on its own;
            # never hold all GPU workers behind a global startup handshake.
            peers=[out]
            work=[(out,j) for j in pending]
        else:
            ready_lock,peers=barrier(out,shard_index,shard_count,
                float(os.environ.get('KAIROS_SCHEDULER_BARRIER_TIMEOUT','2400')))
            work=candidates(peers,shard_index,checkpoint,valid)
        # Claim before launching: every task has one original output owner,
        # while any upgraded node can execute it. Old manifests remain intact.
        iterator=iter(work); iterator_lock=threading.Lock(); stopped=threading.Event()
        pinned = os.environ.get('KAIROS_ALIGNMENT_PIN_GPU') == '1'
        nslots = len(services) * args.workers_per_gpu
        slot_work = [iter(work[i::nslots]) for i in range(nslots)] if pinned else None
        status('running', pending=len(work), concurrency=len(services)*args.workers_per_gpu)
        errors=[]
        def consume(slot):
            while not stopped.is_set():
                with iterator_lock:
                    item=next(slot_work[slot] if pinned else iterator,None)
                if item is None:return
                destination,job=item
                path=destination/job['benchmark']/(job['key']+'.jsonl')
                if valid(path,job,checkpoint):continue
                lock=claim(destination/'task-locks'/job['benchmark']/(job['key']+'.lock'))
                if lock is None:continue
                try:
                    if valid(path,job,checkpoint):continue
                    if path.with_suffix('.failed.json').exists():
                        raise RuntimeError(f'Failed task requires restart with retry: {path}')
                    event=run(job,slot,destination,lock)
                    print(json.dumps(event),flush=True)
                    with (destination/'events.jsonl').open('a') as log:
                        fcntl.flock(log,fcntl.LOCK_EX)
                        log.write(json.dumps(event)+'\n')
                    if not event['ok']:raise RuntimeError(f'Failed task: {path}')
                except BaseException as exc:
                    errors.append(repr(exc));stopped.set();raise
                finally:lock.close()
        with ThreadPoolExecutor(max_workers=len(services)*args.workers_per_gpu) as pool:
            futures=[pool.submit(consume,slot) for slot in range(len(services)*args.workers_per_gpu)]
            remaining=set(futures)
            while remaining:
                done,remaining=wait(remaining,timeout=30,return_when=FIRST_COMPLETED)
                for future in done:future.result()
                status('running', active_consumers=len(remaining))
        if errors:raise RuntimeError('; '.join(errors))
        # Helpers may still be finishing this owner's tasks. Keep the owner lock
        # and services alive until all its receipts are committed.
        deadline=time.monotonic()+float(os.environ.get('KAIROS_DRAIN_TIMEOUT','43200'))
        while True:
            missing=[j for j in queue if not valid(out/j['benchmark']/(j['key']+'.jsonl'),j,checkpoint)]
            if not missing:break
            for job in missing:
                path=out/job['benchmark']/(job['key']+'.jsonl')
                if path.with_suffix('.failed.json').exists():raise RuntimeError(f'Peer failed: {path}')
                lock=claim(out/'task-locks'/job['benchmark']/(job['key']+'.lock'))
                if lock is not None:
                    lock.close()
                    if not valid(path,job,checkpoint):raise RuntimeError(f'Unclaimed missing task: {path}; restart to retry')
            if time.monotonic()>deadline:raise TimeoutError('Timed out draining shared evaluation queue')
            time.sleep(5)
        summary={}
        for job in queue:
            path=out/job['benchmark']/(job['key']+'.jsonl')
            assert valid(path,job,checkpoint)
            r=json.loads(path.read_text());s=summary.setdefault(job['benchmark'],dict(episodes=0,successes=0))
            s['episodes']+=r.get('episodes',1) if job['benchmark']=='robotwin' else 1;s['successes']+=r['successes'] if job['benchmark']=='robotwin' else int(r['success'])
        for s in summary.values():s['success_rate']=s['successes']/s['episodes'] if s['episodes'] else None
        marker='debug-complete.json' if args.debug_jobs_per_benchmark else 'complete.json'
        write_manifest(out/marker,dict(checkpoint=str(checkpoint),benchmarks=summary,
            evaluation_protocol=EVALUATION_PROTOCOL,shard_index=shard_index,shard_count=shard_count,
            jobs=len(queue),episodes=sum(j['episodes'] for j in queue),
            manifest_sha256=hashlib.sha256(mp.read_bytes()).hexdigest()))
        status('complete', jobs=len(queue))
    except BaseException as exc:
        import traceback
        status('failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if ready_lock:ready_lock.close()
        for p,_,_ in services:
            if p and p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        for log in logs:log.close()


from evaluation.frame31_balanced import shard_jobs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workdir',type=Path,required=True,help='Exact training run directory')
    p.add_argument('--training-root',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    p.add_argument('--workers-per-gpu',type=int,default=4)
    p.add_argument('--cpu-threads',type=int,default=1)
    p.add_argument('--egl-devices',default=os.environ.get('KAIROS_EGL_DEVICES'))
    p.add_argument('--policy-timeout',type=float,default=1800)
    p.add_argument('--result-tag',default='')
    p.add_argument('--benchmarks',nargs='+',choices=DEFAULT_BENCHMARKS,default=None,
                   help='Select benchmark queues; default preserves the four-benchmark suite')
    p.add_argument('--robocasa50-posefix',action='store_true')
    p.add_argument('--short-window-protocol',action='store_true')
    p.add_argument('--robocasa-aligned',action='store_true',help='Versioned RoboCasa state/frame/RNG/tracking fixes')
    p.add_argument('--render-check',action='store_true')
    p.add_argument('--port',type=int,default=8100)
    p.add_argument('--interval',type=int,default=60)
    p.add_argument('--stable-seconds',type=int,default=60)
    p.add_argument('--checkpoint-pattern',default='*-ema.safetensors',
                   help='Recursive checkpoint filename glob; use step-*.safetensors for ordinary and EMA weights')
    p.add_argument('--ready-timeout',type=int,default=900)
    p.add_argument('--retry-incomplete',action='store_true',help='Archive inspected failed/partial attempts and retry missing results under checkpoint lock')
    p.add_argument('--once',action='store_true');p.add_argument('--plan',action='store_true')
    p.add_argument('--debug-jobs-per-benchmark',type=int,default=0,
                   help='Isolated smoke run; never writes a full completion marker')
    a=p.parse_args()
    a.benchmarks=list(DEFAULT_BENCHMARKS if a.benchmarks is None else a.benchmarks)
    if len(a.benchmarks)!=len(set(a.benchmarks)):p.error('--benchmarks must not contain duplicates')
    a.gpus=a.gpus.split(',')
    assert a.workers_per_gpu>0 and len(a.gpus)==len(set(a.gpus)) and a.interval>0
    a.workdir=a.workdir.resolve();assert a.workdir.is_dir()
    assert not a.result_tag or (a.result_tag not in ('.','..') and '/' not in a.result_tag)
    if os.environ.get('KAIROS_EVAL_PROFILE')!='all_data':p.error('G32 requires KAIROS_EVAL_PROFILE=all_data')
    if not a.short_window_protocol or not a.robocasa_aligned:
        p.error('G32 requires --robocasa-aligned --short-window-protocol')
    if a.robocasa50_posefix:p.error('Legacy RoboCasa50 posefix cannot be mixed with G32')
    assert a.policy_timeout > 0
    validate_deployment(ROOT)
    if a.plan:
        checkpoints=newest_first(a.workdir.glob(a.checkpoint_pattern))
        if not checkpoints:p.error('No checkpoint matches the requested EMA pattern')
        for checkpoint in checkpoints:checkpoint_receipt(checkpoint)
        try:queue=build_queue(checkpoints[0],a)
        except ValueError as exc:p.error(str(exc))
        shard_count=int(os.environ.get('KAIROS_EVAL_SHARD_COUNT','1'))
        shard_index=int(os.environ.get('KAIROS_EVAL_SHARD_INDEX','0'))
        print(json.dumps(dict(workdir=str(a.workdir), checkpoints=[str(x) for x in checkpoints],
                              gpus=a.gpus, workers_per_gpu=a.workers_per_gpu,
                              shard_index=shard_index,shard_count=shard_count,
                              benchmarks=a.benchmarks,
                              jobs=len(queue),episodes=sum(j['episodes'] for j in queue),
                              queue_sha256=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()), indent=2), flush=True)
        return
    # Keep user tags and the G32 method, prompts, semantics, and scene protocol.
    a.result_tag=(a.result_tag+'-' if a.result_tag else '')+'goaldiv375k-exec16-16-24-36-40'
    if 'robotwin' in a.benchmarks:
        a.result_tag+='-robotwin-sim-chunk64'
    shard_count=int(os.environ.get('KAIROS_EVAL_SHARD_COUNT','1'))
    shard_index=int(os.environ.get('KAIROS_EVAL_SHARD_INDEX','0'))
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        p.error('Invalid evaluation shard configuration')
    if shard_count > 1:
        a.result_tag += f'-shard{shard_index}of{shard_count}'
    a.egl_map=preflight(a,ROOT)
    if a.render_check:return
    cache=ROOT/'env/cache';cache.mkdir(parents=True,exist_ok=True)
    shard = os.environ.get('KAIROS_EVAL_SHARD_INDEX', '0')
    with (cache/('watch-'+hashlib.sha256((str(a.workdir)+'-'+shard).encode()).hexdigest()[:12]+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen={};finished=set()
        while True:
            candidates=[]
            discovered=list(a.workdir.glob(a.checkpoint_pattern))
            for ckpt in discovered:
                try:checkpoint_receipt(ckpt)
                except (OSError, ValueError):continue
                st=ckpt.stat();sig=(st.st_size,st.st_mtime_ns)
                old=seen.get(ckpt)
                if old is None or old[0]!=sig:seen[ckpt]=(sig,time.monotonic())
                elif time.monotonic()-old[1]>=a.stable_seconds and st.st_size>0:candidates.append(ckpt)
            # Select one model, then rescan. New saves must not wait behind an
            # entire stale snapshot of older models. Never preempt a live run.
            ran=False
            for ckpt in newest_first(discovered):
                identity=hashlib.sha256(str(ckpt).encode()).hexdigest()[:12]
                claim=ROOT/'env/results/auto'/f'{ckpt.stem}-{identity}'
                result_tag=result_tag_for_checkpoint(a.result_tag,ckpt)
                if result_tag: claim=claim/result_tag
                if a.debug_jobs_per_benchmark:
                    claim=claim/f'debug-{a.debug_jobs_per_benchmark}'
                marker='debug-complete.json' if a.debug_jobs_per_benchmark else 'complete.json'
                if ckpt in finished:continue
                if (claim/marker).exists():
                    saved=json.loads((claim/'manifest.json').read_text())
                    completed=json.loads((claim/marker).read_text())
                    if completed.get('evaluation_protocol')!=EVALUATION_PROTOCOL or completed.get('manifest_sha256')!=hashlib.sha256((claim/'manifest.json').read_bytes()).hexdigest():
                        raise ValueError('Completion marker belongs to a different manifest/protocol')
                    if saved.get('jobs')!=build_queue(ckpt,a):
                        raise ValueError('Completed shard no longer matches the requested queue')
                    if saved.get('evaluation_code_sha256')!=evaluation_code_identity(ROOT):
                        raise ValueError('Completed results were produced by a different evaluator revision')
                    if saved.get('checkpoint_receipt')!=checkpoint_receipt(ckpt):
                        raise ValueError('Completed checkpoint changed')
                    if any(not valid(claim/j['benchmark']/(j['key']+'.jsonl'),j,ckpt) for j in saved['jobs']):
                        raise ValueError('Completion marker has missing results')
                    continue
                # Give the newest unfinished save its stability window before
                # starting a potentially long evaluation of an older model.
                if ckpt not in candidates:break
                claim.mkdir(parents=True,exist_ok=True)
                with (claim/'evaluation.lock').open('a') as checkpoint_lock:
                    fcntl.flock(checkpoint_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    evaluate(ckpt,a)
                finished.add(ckpt)
                ran=True
                break
            if ran:continue
            if a.once and discovered and all(c in candidates or c in finished for c in discovered):return
            time.sleep(a.interval)

if __name__=='__main__':main()
