"""Wait for a complete, stable checkpoint, then launch the existing full suite once."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import time


def complete_signature(path):
    try:
        before=path.stat()
        with path.open('rb') as f:
            raw=f.read(8)
            if len(raw)!=8:return None
            n=struct.unpack('<Q',raw)[0]
            if not 0<n<100_000_000:return None
            raw=f.read(n)
            if len(raw)!=n:return None
            header=json.loads(raw)
            if not isinstance(header,dict):return None
        tensors=[v for k,v in header.items() if k!='__metadata__']
        if not tensors:return None
        ranges=sorted(tuple(t['data_offsets']) for t in tensors)
        end=0
        for start,stop in ranges:
            if start!=end or stop<start:return None
            end=stop
        after=path.stat()
        sig=(after.st_size,after.st_mtime_ns,after.st_ino)
        if before.st_size!=8+n+end or sig!=(before.st_size,before.st_mtime_ns,before.st_ino):return None
        return sig
    except (FileNotFoundError,ValueError,KeyError,TypeError,struct.error):
        return None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workdir',type=Path,required=True)
    p.add_argument('--step',type=int,default=30000)
    p.add_argument('--interval',type=float,default=30)
    p.add_argument('--stable-seconds',type=float,default=60)
    p.add_argument('--timeout',type=float,default=0,help='0 means wait indefinitely')
    p.add_argument('--plan',action='store_true')
    a=p.parse_args()
    if a.step<=0 or a.interval<=0 or a.stable_seconds<0 or a.timeout<0:p.error('Invalid wait limits')
    root=Path(__file__).resolve().parents[1];work=a.workdir.resolve()
    if not work.is_dir():p.error('Training run does not exist: '+str(work))
    checkpoint=work/f'step-{a.step}-ema.safetensors'
    command=['bash',str(root/'scripts/eval_8gpu_watch.sh'),'--checkpoint-pattern',checkpoint.name,'--once','--result-tag','pool-short-v6','--robocasa-aligned','--short-window-protocol']
    print(json.dumps(dict(event='wait_plan',checkpoint=str(checkpoint),benchmarks='all six',gpus=os.environ.get('KAIROS_GPU_LIST','0,1,2,3,4,5,6,7'),result_protocol='pool-short-v6-official-task-v1',command=command)),flush=True)
    if a.plan:return
    cache=root/'env/cache';cache.mkdir(parents=True,exist_ok=True)
    lock=(cache/('wait-checkpoint-'+hashlib.sha256(str(checkpoint).encode()).hexdigest()[:16]+'.lock')).open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A watcher/evaluation for this exact checkpoint already holds the lock')
    started=time.monotonic();signature=None;stable_since=None
    while True:
        now=time.monotonic();current=complete_signature(checkpoint)
        if current is None:signature=None;stable_since=None
        elif current!=signature:signature=current;stable_since=now
        if current is not None and now-stable_since>=a.stable_seconds:break
        print(json.dumps(dict(event='waiting_checkpoint',checkpoint=str(checkpoint),complete=current is not None,stable_seconds=round(now-stable_since,1) if stable_since is not None else 0,elapsed_seconds=round(now-started,1))),flush=True)
        if a.timeout and now-started>=a.timeout:raise SystemExit('Timed out waiting; no evaluation was launched')
        time.sleep(a.interval)
    print(json.dumps(dict(event='checkpoint_ready',checkpoint=str(checkpoint),signature=signature)),flush=True)
    os.environ['KAIROS_TRAIN_WORKDIR']=str(work)
    # Keep watcher lock across exec, throughout evaluation. Existing suite also
    # locks the training run and checkpoint, and reuses validated completed jobs.
    os.set_inheritable(lock.fileno(),True)
    os.execvp(command[0],command)

if __name__=='__main__':main()
