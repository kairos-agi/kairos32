import pytest
from kairos.inference.task_prompt import model_prompt, POV

@pytest.mark.parametrize('benchmark', ['libero', 'libero_plus',  'robocasa50', 'robotwin'])
def test_preserve_raw_task(benchmark):
    raw = 'Pick up the red cup, and put it on the plate.'
    assert model_prompt(benchmark, raw) == model_prompt(benchmark, POV + raw) == raw

@pytest.mark.parametrize('value', ['', None, 'The video shows Franka Panda operating.'])
def test_reject_invalid_task(value):
    with pytest.raises(ValueError): model_prompt('libero', value)
