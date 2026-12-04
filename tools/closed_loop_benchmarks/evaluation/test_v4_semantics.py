"""Released semantic binding tests, independent of a historical training checkout."""
import copy
import json
from pathlib import Path
import pytest
from evaluation import semantics


def test_bundled_contract_and_tampering(tmp_path, monkeypatch):
    semantics.validate_binding()
    run = tmp_path / 'run'
    run.mkdir()
    for name in semantics.BINDING['run_files']:
        target = run / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((semantics.RUN / name).read_bytes())
    monkeypatch.setattr(semantics, 'RUN', run)
    semantics.validate_binding()
    first = next(iter(semantics.BINDING['run_files']))
    with (run / first).open('ab') as handle:
        handle.write(b' ')
    with pytest.raises(ValueError, match='Frozen run contract changed'):
        semantics.validate_binding()


def test_health_requires_native_heads_masks_and_code(monkeypatch):
    monkeypatch.setattr(semantics, 'native_model_identity', lambda: 'native-code')
    health = dict(
        semantic_contract=json.loads(Path(semantics.__file__).with_name('semantic_contract.json').read_text()),
        semantic_contract_sha256=semantics.BINDING['semantic_sha256'],
        inactive_slot_mode='uas_input_mask_v1', normalization_identity='stats',
        model_contract=dict(benchmark_heads=list(semantics.HEADS),
                            benchmark_head_routes=semantics.HEAD_ROUTES,
                            uas_input_mask=True, strict_load=True,
                            model_snapshot_sha256='native-code'))
    semantics.health_semantics(health)
    assert semantics.result_semantics(health)['model_snapshot_sha256'] == 'native-code'
    for field, value in [('model_snapshot_sha256', 'historical-code'),
                          ('strict_load', False), ('uas_input_mask', False),
                          ('benchmark_heads', ['libero'])]:
        bad = copy.deepcopy(health)
        bad['model_contract'][field] = value
        with pytest.raises(ValueError):
            semantics.health_semantics(bad)
    health.pop('inactive_slot_mode')
    with pytest.raises(ValueError):
        semantics.health_semantics(health)
