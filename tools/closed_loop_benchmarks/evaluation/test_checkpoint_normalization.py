"""Bundled stats must match both checkpoint metadata and the frozen manifest."""
import json
from pathlib import Path
import shutil
import numpy as np
import pytest
from safetensors.numpy import save_file
from evaluation import tos_run_contract as contract
from evaluation.normalization import TrainingNormalizer


@pytest.fixture
def normalization_checkpoint(tmp_path, monkeypatch):
    run = tmp_path / 'bundle'
    shutil.copytree(contract.RUN, run)
    manifest = json.loads((run / 'normalization_manifest.json').read_text())
    rc50 = next(x for x in manifest['files'] if x['benchmark'] == 'robocasa50')
    public_files = manifest['files']
    metadata = dict(kairos_uas_normalization=json.dumps({'files': public_files}),
                    kairos_rc50_action_target_contract=json.dumps({'normalization_sha256': rc50['sha256']}))
    checkpoint = tmp_path / 'model.safetensors'
    save_file({'w': np.ones(1, np.float32)}, str(checkpoint), metadata=metadata)
    monkeypatch.setattr(contract, 'RUN', run)
    monkeypatch.setattr(contract, 'bound_run', lambda checkpoint: run)
    return checkpoint, run


def test_bound_stats_resolve_inside_bundle(normalization_checkpoint):
    checkpoint, run = normalization_checkpoint
    binding = contract.normalization_binding(checkpoint)
    assert set(binding['benchmarks']) == set(contract.SOURCES)
    for benchmark, item in binding['benchmarks'].items():
        assert Path(item['path']).parent == run / 'normalization'
        normalizer = TrainingNormalizer(None, benchmark, checkpoint)
        values, mask = normalizer.state(np.zeros(256, np.float32))
        assert np.isfinite(values).all()
        assert np.count_nonzero(values[~mask]) == 0


def test_tampered_stats_fail(normalization_checkpoint):
    checkpoint, run = normalization_checkpoint
    (run / 'normalization/libero.json').write_text('{}')
    with pytest.raises(ValueError, match='normalization differs'):
        contract.normalization_binding(checkpoint)
