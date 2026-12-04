"""Execute the upstream vector rollout, recording and seed-preserving repair layout."""
import os
import sys
from pathlib import Path
import numpy as np
from protocol import OUT,TASKS,inventory


def main(shard, single):
    from bridge import rp,create_env,Translation,Policy,EXECUTE
    rp.create_eval_env=create_env
    rp.rldx_format.parse=lambda *args,**kwargs:Translation()
    reference = os.environ.get('RC50_REFERENCE_CASE') == '1'
    for task in (['PnPCounterToSink'] if reference else TASKS[3*shard:3*shard+3]):
        out=OUT/task;out.mkdir(exist_ok=True,parents=True)
        for lane in (range(5) if single else [0]):
            keys=inventory()
            if all((task,l,ep) in keys for l in ([lane] if single else range(5)) for ep in range(10)):continue
            port=28240+int(os.environ.get('RC50_SINGLE_GPU') or shard); policy=Policy(f'http://127.0.0.1:{port}',task,lane)
            limit=1000 if task=='OpenDoubleDoor' else 720
            cfg=rp.WrapperConfigs(video=rp.VideoConfig(video_dir=str(out),max_episode_steps=limit),multistep=rp.MultiStepConfig(video_delta_indices=np.array([0]),state_delta_indices=np.array([0]),n_action_steps=EXECUTE,max_episode_steps=limit,terminate_on_success=True))
            try:
                rp.run_rollout_gymnasium_policy(env_name=f'robocasa_panda_omron/{task}_PandaOmron_Env',policy=policy,wrapper_configs=cfg,n_episodes=1 if reference else (10 if single else 50),n_envs=1 if single or reference else 5,video_dir=str(out),seed=42,env_layout=5 if single or reference else 0,env_idx_offset=lane)
            finally:policy.pool.shutdown(wait=True)
        if reference:
            import json
            from protocol import RUN, AUDIT
            data=AUDIT/'pass0'/task
            read=lambda name:[json.loads(line) for line in (data/f'lane0-{name}.jsonl').read_text().splitlines()]
            init, inputs, end=read('init'),read('input'),read('end')
            outcomes=inventory()
            if len(init)!=1 or not inputs or inputs[0]['step']!=0 or any(x['bad'] for x in inputs) or set(outcomes)!={(task,0,0)} or not end:
                raise ValueError('Incomplete or invalid reference rollout')
            ok=outcomes[task,0,0][0]
            if ok != any(x['success'] for x in end): raise ValueError('Simulator and video outcome disagree')
            receipt=dict(benchmark='robocasa50',mode='rldx-reference-1',init=init[0],success=ok,steps=next((x['step'] for x in end if x['success']),end[-1]['step']),checkpoint_sha256=os.environ['RC_CHECKPOINT_SHA256'],normalization_sha256=json.loads((Path(__file__).parent/'perturbation.json').read_text())['variant_sha256'])
            (RUN/'reference-case.json').write_text(json.dumps(receipt,indent=2)+'\n');return
        assert sum(k[0]==task for k in inventory())==50,('missing mp4',task)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2]=='single')
