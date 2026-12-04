"""Separate benchmark statistics cannot be substituted for one another."""
import pytest
from evaluation.test_checkpoint_normalization import normalization_checkpoint
from evaluation import tos_run_contract as contract


def test_rc50_cannot_use_libero_stats(normalization_checkpoint):
    checkpoint, run = normalization_checkpoint
    (run / 'normalization/robocasa50.json').write_bytes((run / 'normalization/libero.json').read_bytes())
    with pytest.raises(ValueError, match='robocasa50'):
        contract.normalization_binding(checkpoint)
