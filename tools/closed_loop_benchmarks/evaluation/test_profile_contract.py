"""Compatibility module must expose the same strict bundled config loader."""
from evaluation import profile_contract, tos_run_contract

def test_profile_alias_uses_native_bundled_contract():
    assert profile_contract.load_training_config is tos_run_contract.load_training_config
