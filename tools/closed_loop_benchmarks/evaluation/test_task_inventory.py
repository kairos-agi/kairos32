import hashlib,json,shutil
from pathlib import Path
from evaluation.task_inventory import load_inventory

def test_packaged_inventory_without_cache(tmp_path):
    source=Path(__file__).parent/'assets/full-eval-task-inventory.json'
    target=tmp_path/'evaluation/assets';target.mkdir(parents=True)
    shutil.copy(source,target)
    assert load_inventory(tmp_path)==json.loads(source.read_text())

def test_current_profiles_have_identical_queues(monkeypatch):
    from evaluation.watch_suite import inventory,short_window_job,shard_jobs
    queues=[]
    for profile in ('no_selfcollected','all_data'):
        monkeypatch.setenv('KAIROS_EVAL_PROFILE',profile)
        queues.append([short_window_job(j) for j in inventory()])
    assert queues[0]==queues[1]
    from collections import Counter
    assert Counter(job['benchmark'] for job in queues[0]) == {
        'libero': 2000, 'libero_plus': 10030, 'robotwin': 100, 'robocasa50': 1200,
    }
    assert sum(job['episodes'] for job in queues[0]) == 23230

    robotwin=next(j for j in queues[0] if j['benchmark']=='robotwin')
    opts=dict(zip(robotwin['args'][::2],robotwin['args'][1::2]))
    assert (opts['--horizon'],opts['--execute-steps'])==('64','32')

    left=shard_jobs(queues[0],2,0);right=shard_jobs(queues[0],2,1)
    left_keys={j['benchmark']+'/'+j['key'] for j in left}
    right_keys={j['benchmark']+'/'+j['key'] for j in right}
    all_keys={j['benchmark']+'/'+j['key'] for j in queues[0]}
    assert not left_keys & right_keys
    assert left_keys | right_keys == all_keys
    assert sum(j['episodes'] for j in left)==sum(j['episodes'] for j in right)

    from evaluation.full_suite import ROBOCASA50_EXCLUDED_TASKS
    rc50=[j for j in queues[0] if j['benchmark']=='robocasa50']
    tasks={j['args'][j['args'].index('--task')+1] for j in rc50}
    assert len(rc50)==1200 and len(tasks)==24
    assert not tasks & ROBOCASA50_EXCLUDED_TASKS
