"""Load native Kairos inference using the bundled checkpoint contract."""
from evaluation.g32_model import load_model as load_g32_model
from evaluation.tos_run_contract import load_training_config


def load_model(training_root, checkpoint, scratch, config_loader=None):
    return load_g32_model(training_root, checkpoint, scratch,
                          config_loader=config_loader or load_training_config)
