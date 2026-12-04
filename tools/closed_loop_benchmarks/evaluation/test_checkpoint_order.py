import os
import sys
from types import SimpleNamespace
from evaluation import watch_suite


def test_step_order_ignores_copy_time_and_prefers_ema(tmp_path):
    names=['step-5000.safetensors','step-25000.safetensors','step-25000-ema.safetensors',
           'step-10000-ema.safetensors']
    paths=[]
    for i,name in enumerate(names):
        path=tmp_path/name;path.write_bytes(b'x');os.utime(path,(100+i,100+i));paths.append(path)
    os.utime(paths[0],(999,999))
    assert [p.name for p in watch_suite.newest_first(paths)]==[
        'step-25000-ema.safetensors','step-25000.safetensors',
        'step-10000-ema.safetensors','step-5000.safetensors']


def test_rescans_after_each_model_and_once_drains_all(tmp_path,monkeypatch):
    workdir=tmp_path/'training';workdir.mkdir()
    for step in [10,20,30]:(workdir/f'step-{step}-ema.safetensors').write_bytes(b'x')
    clock=[0.];evaluated=[]
    def sleep(seconds):
        clock[0]+=seconds
        assert clock[0]<20,'Watcher failed to finish'
    def evaluate(path,args):
        evaluated.append(path.name)
        if len(evaluated)==1:
            (workdir/'step-40-ema.safetensors').write_bytes(b'x')
    monkeypatch.setenv('KAIROS_EVAL_PROFILE','all_data')
    monkeypatch.setattr(watch_suite,'validate_deployment',lambda *args:None)
    monkeypatch.setattr(watch_suite,'checkpoint_receipt',lambda *args:None)
    monkeypatch.setattr(watch_suite,'semantic_identity',lambda *args:'test-semantic')
    monkeypatch.setattr(watch_suite,'ROOT',tmp_path)
    monkeypatch.setattr(watch_suite,'preflight',lambda *args:{})
    monkeypatch.setattr(watch_suite,'evaluate',evaluate)
    monkeypatch.setattr(watch_suite,'time',SimpleNamespace(monotonic=lambda:clock[0],sleep=sleep))
    monkeypatch.setattr(sys,'argv',['watch_suite','--workdir',str(workdir),
        '--short-window-protocol','--robocasa-aligned','--once','--stable-seconds','1','--interval','1'])
    watch_suite.main()
    assert evaluated==['step-30-ema.safetensors','step-40-ema.safetensors',
                       'step-20-ema.safetensors','step-10-ema.safetensors']
