import json
import pytest
from evaluation.watch_suite import short_window_job,valid
from evaluation.server import EVALUATION_PROTOCOL,PROMPT_CONTRACT

@pytest.mark.parametrize('benchmark',['libero','libero_plus','robocasa50','robotwin'])
def test_explicit_protocol(benchmark):
    original=dict(benchmark=benchmark,args=['--horizon','32','--execute-steps','8'])
    j=short_window_job(original);opts=dict(zip(j['args'][::2],j['args'][1::2]))
    assert int(opts['--horizon'])==(64 if benchmark=='robotwin' else 36)
    assert int(opts['--execute-steps'])==(32 if benchmark=='robotwin' else 24)
    assert original['args']==['--horizon','32','--execute-steps','8']

@pytest.mark.parametrize('old_steps',[8,12])
def test_reject_old_execution_result(tmp_path,old_steps):
    p=tmp_path/'r.jsonl';ckpt=tmp_path/'model'
    j=short_window_job(dict(benchmark='libero',args=['--episode-offset','0']))
    row=dict(denoising_steps=5,evaluation_protocol=EVALUATION_PROTOCOL,prompt_contract=PROMPT_CONTRACT,checkpoint=str(ckpt),benchmark='libero',episode=0,policy_calls=1,horizon=36,execute_steps=old_steps)
    p.write_text(json.dumps(row))
    with pytest.raises(AssertionError,match='Protocol mismatch'):valid(p,j,ckpt)
    row['execute_steps']=24;p.write_text(json.dumps(row));assert valid(p,j,ckpt)
