"""Source-locked RLDX task table and video-keyed score (no CSV/attempt double count)."""
import hashlib
import json
import os
import re
from pathlib import Path
ROOT=Path(os.environ['RC_EXP']); RUN=Path(os.environ['RC_RUN'])
RLDX=Path(os.environ['RLDX_ROOT'])
OUT=Path(os.environ['RC_RESULTS']); AUDIT=Path(os.environ['RC_AUDIT'])
SCRIPT=RLDX/'run_scripts/eval/robocasa_kitchen/eval_robocasa.sh'
block=re.search(r'^TASK_NAMES=\((.*?)^\)',SCRIPT.read_text(),re.S|re.M)
TASKS=re.findall(r'"([A-Za-z0-9_]+)"',block.group(1));assert len(set(TASKS))==len(TASKS)==24
EXPECTED={(task,lane,ep) for task in TASKS for lane in range(5) for ep in range(10)}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def inventory():
    rows={}
    for task in TASKS:
        for p in (OUT/task).glob('*.mp4'):
            m=re.fullmatch(r'robocasa_panda_omron/'+task+r'_PandaOmron_Env_env(\d+)-episode_(\d+)-(success|failure)\.mp4',p.name.replace('robocasa_panda_omron_', 'robocasa_panda_omron/',1))
            if not m:continue  # temporary recorder file, no outcome yet
            key=(task,int(m[1]),int(m[2]));assert key in EXPECTED and key not in rows,(key,p)
            rows[key]=(m[3]=='success',p)
    return rows

def audits(gen,kind):
    out={}
    for f in (AUDIT/f'pass{gen}').glob(f'*/lane*-{kind}.jsonl'):
        lane=int(f.name.split('-')[0][4:])
        for l in f.read_text().splitlines():
            d=json.loads(l);k=(f.parent.name,lane,d['episode']);entry=out.setdefault(k,[]);entry.append(d)
    return out

def inspect(gen):
    rows=inventory();assert set(rows)==EXPECTED, f'incomplete: {len(rows)}/1200'
    starts={}; inputs={}; source={}
    for i in range(gen+1):
        ini=audits(i,'init'); inp=audits(i,'input')
        for k,ds in ini.items():
            assert k in EXPECTED and len(ds)>=1
            d=ds[0]; assert all(v['init_sha256']==d['init_sha256'] and v['scene']==d['scene'] for v in ds),('inconsistent same-pass reset',k)
            if k in starts: assert starts[k]['init_sha256']==d['init_sha256'] and starts[k]['scene']==d['scene'],('different repair initialization',k,starts[k],d)
            assert k in inp and any(v['step']==0 for v in inp[k]),('no actual policy input',k)
            starts[k]=d;inputs[k]=inp[k];source[k]=i
    assert set(starts)==EXPECTED, f'missing init receipts: {len(starts)}/1200'
    bad=[k for k,v in inputs.items() if any(row['bad'] for row in v)]
    return rows,starts,inputs,source,bad

if __name__=='__main__':
    import sys,subprocess
    cmd=sys.argv[1]
    if cmd=='plan':
        ds=SCRIPT.read_text();assert all(x in ds for x in ['N_ACTION_STEPS=16','MAX_EPISODE_STEPS=720','MAX_STEPS_OVERRIDES=OpenDoubleDoor=1000','SEED=42','N_ENVS="${N_ENVS:-5}"']);
        files=['rldx/eval/rollout_policy.py','rldx/eval/sim/wrapper/multistep_wrapper.py','rldx/eval/sim/wrapper/video_recording_wrapper.py','run_scripts/eval/robocasa_kitchen/eval_robocasa.sh','run_scripts/eval/robocasa_kitchen/kitchen_protocol/detect.py','run_scripts/eval/robocasa_kitchen/kitchen_protocol/repair.py','external_dependencies/robocasa/robocasa/utils/gym_utils/gymnasium_basic.py','external_dependencies/robocasa/robocasa/utils/gym_utils/gymnasium_groot.py']
        cfg=dict(checkpoint=Path(os.environ['KAIROS_CHECKPOINT']).name,rldx_commit='021f77618318b96eab3a7de2665a2e7813a1dfca',tasks=TASKS,episodes_per_task=50,episodes=1200,lanes=5,seed=42,predict=36,execute=24,limits={t:1000 if t=='OpenDoubleDoor' else 720 for t in TASKS},source_sha256={f:sha(RLDX/f) for f in files},adapter_sha256={f:sha(ROOT/f) for f in ['bridge.py','driver.py','protocol.py','launch.sh','repair_lanes.sh','egl_release.py','frame_quality.py','serve_local.sh','serve_variant.py','actionnorm_0p85pct.json','perturbation.json']})
        dest=ROOT/'experiment.json'
        if json.loads(dest.read_text()) != cfg: raise ValueError('protocol or implementation changed')
        plan={k:cfg[k] for k in ['checkpoint','episodes','lanes','predict','execute']}
        if os.environ.get('RC50_REFERENCE_CASE')=='1':
            plan.update(mode='rldx-reference-1',episodes=1,lanes=1,task='PnPCounterToSink',episode=36,constructor_seed=42,reset_seed=231,max_steps=720)
        print(json.dumps(plan))
    elif cmd=='quality':
        gen=int(sys.argv[2]);rows,starts,inputs,source,bad=inspect(gen)
        mpath=OUT/'swap_manifest.json';m=json.loads(mpath.read_text()); flag={(x['task'],x['env'],x['ep']) for x in m['contaminated']}
        for k in bad:
            if k not in flag:
                suc,p=rows[k];m['contaminated'].append(dict(task=k[0],env=k[1],ep=k[2],out_before='success' if suc else 'failure',mp4=p.name,reason='actual_policy_input_band_score',med=-1.,gap=0.,lag1m=0.))
        mpath.write_text(json.dumps(m,indent=2));(RUN/f'swap-pass{gen}.json').write_text(json.dumps(m,indent=2))
        if m['contaminated']:print('needs repair',len(m['contaminated']),flush=True);sys.exit(10)
        if m.get('undecodable'): raise ValueError('undecodable videos: refusing final score')
        report=dict(status='final',success=sum(s for s,p in rows.values()),episodes=len(rows),per_task={t:sum(v[0] for k,v in rows.items() if k[0]==t) for t in TASKS},bad_policy_inputs=0,flagged_videos=0,undecodable_videos=len(m.get('undecodable',[])),repair_rounds=gen,protocol='RLDX kitchen with Kairos 36/24 and EGL fix')
        report['success_rate']=report['success']/report['episodes']
        with (RUN/'episodes.tmp').open('w') as f:
            for k,(suc,p) in sorted(rows.items()):f.write(json.dumps(dict(task=k[0],lane=k[1],episode=k[2],success=suc,video_name=p.name,init=starts[k],pass_index=source[k]))+'\n')
        episodes=RUN/'episodes.jsonl'; (RUN/'episodes.tmp').replace(episodes)
        preflight=json.loads((RUN/'cpu-preflight.json').read_text())
        report.update(
            numerical_execution=preflight['checkpoint_receipt']['numerical_execution'],
            preflight_sha256=sha(RUN/'cpu-preflight.json'),
        )
        report.update(model_snapshot_sha256=preflight['model_snapshot_sha256'], evaluation_code_sha256=sha(ROOT.parents[1]/'deployment-g32.json'), checkpoint_sha256=os.environ['RC_CHECKPOINT_SHA256'], protocol_sha256=sha(ROOT/'experiment.json'), normalization_sha256=sha(ROOT/'actionnorm_0p85pct.json'), episodes_sha256=sha(episodes))
        (RUN/'final.pending').write_text(json.dumps(report,indent=2)+'\n')
    else:raise ValueError(cmd)
