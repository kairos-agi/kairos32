import copy
import torch.nn as nn
from mmengine.registry import Registry

MODELS = Registry('model')
SCHEDULERS = Registry('scheduler')
OPTIMIZERS = Registry('optimizer')
LR_SCHEDULERS = Registry('lr_scheduler')
PIPELINES = Registry('model_pipeline')

TRAINERS = Registry('trainer')

def build_model_pipeline(cfg):
    
    model_cls = PIPELINES.get(cfg['type'])
    if model_cls is None:
        raise ValueError(f"Model class {cfg['type']} not found in registry.")

    _cfg = copy.deepcopy(cfg)
    _cfg.pop('type')


    return model_cls(config=_cfg)

def build_model(module, **kwargs):
    if module is None:
        return None
    elif isinstance(module, dict):
        cfg = copy.deepcopy(module)
        for k, v in kwargs.items():
            cfg[k] = v
        return MODELS.build(cfg)
    elif isinstance(module, nn.Module):
        return module
    else:
        raise TypeError(f"Only support dict and nn.Module, but got {type(module)}.")

def build_scheduler(module, **kwargs):
    if module is None:
        return None
    elif isinstance(module, dict):
        cfg = copy.deepcopy(module)
        for k, v in kwargs.items():
            cfg[k] = v
        return SCHEDULERS.build(cfg)
    else:
        raise TypeError(f"Only support dict, but got {type(module)}.")

def build_optimizer(cfg, **kwargs):
    _cfg = copy.deepcopy(cfg)
    for k, v in kwargs.items():
        _cfg[k] = v
    return OPTIMIZERS.build(_cfg)

def build_lr_scheduler(cfg, **kwargs):
    _cfg = copy.deepcopy(cfg)
    for k, v in kwargs.items():
        _cfg[k] = v
    return LR_SCHEDULERS.build(_cfg)

def build_trainer(cfg):
    _cfg = copy.deepcopy(cfg)
    return TRAINERS.build(_cfg)

