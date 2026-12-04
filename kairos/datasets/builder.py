import sys
import os
import time
import warnings
import copy

import torch
from mmengine.registry import Registry

from torch.utils.data.dataset import ConcatDataset as _ConcatDataset
from torch.utils.data.dataset import ChainDataset as _ChainDataset
from torch.utils.data.dataset import IterableDataset as _IterableDataset
from torch.utils.data.dataset import Dataset as _Dataset

from mmengine.dist import get_dist_info

from kairos.commons.mem_utils import get_cpu_memory_info, get_cuda_memory_info

DATASETS = Registry('dataset')
DATA_PIPELINES = Registry('data_pipeline')
DATACOLLATORS = Registry('data_collator')

PREDEFINE_KEYS = ['pipeline', 'vqa_template']

# ***************************************************************************
# dataset wrappers

@DATASETS.register_module()
class ConcatDataset(_ConcatDataset):
    def __init__(self, datasets):
        super().__init__(datasets)


@DATASETS.register_module()
class HeterogeneousConcatDataset(_Dataset):
    """Concat datasets that may use different native index types.

    ``SameDatasetBatchSampler`` yields ``(dataset_idx, local_idx)``. The
    local index is forwarded unchanged so string bucket keys from
    ``DistributedBucketIndexSampler_V3`` keep working.
    """

    def __init__(self, datasets, dataset_names=None):
        if not datasets:
            raise ValueError('HeterogeneousConcatDataset requires at least one dataset')
        self.datasets = list(datasets)
        if dataset_names is None:
            self.dataset_names = [
                getattr(ds, 'dataset_name', None) or type(ds).__name__
                for ds in self.datasets
            ]
        else:
            if len(dataset_names) != len(datasets):
                raise ValueError(
                    f'dataset_names length ({len(dataset_names)}) must match '
                    f'datasets ({len(datasets)})'
                )
            self.dataset_names = list(dataset_names)
        total = 0
        self.cumulative_sizes = []
        for ds in self.datasets:
            total += len(ds)
            self.cumulative_sizes.append(total)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, index):
        if not (isinstance(index, (tuple, list)) and len(index) == 2):
            raise TypeError(
                'HeterogeneousConcatDataset expects (dataset_idx, local_idx), '
                f'got {type(index)!r}: {index!r}'
            )
        ds_idx, local_idx = index
        item = self.datasets[int(ds_idx)][local_idx]
        self._attach_dataset_sample_id(item, ds_idx, local_idx)
        # V4 ImageAspectRaitioBucketDataset returns a list of samples even when
        # its inner batch_size=1. Unwrap that so concat collate sees a dict,
        # matching Galaxea / InternData-A1.
        if (
            isinstance(item, list)
            and len(item) == 1
            and isinstance(item[0], dict)
        ):
            return item[0]
        return item

    def _attach_dataset_sample_id(self, item, ds_idx, local_idx):
        target = item
        if (
            isinstance(item, list)
            and len(item) == 1
            and isinstance(item[0], dict)
        ):
            target = item[0]
        if not isinstance(target, dict):
            return
        try:
            local = int(local_idx)
        except (TypeError, ValueError):
            return
        ds_idx = int(ds_idx)
        offset = 0 if ds_idx == 0 else int(self.cumulative_sizes[ds_idx - 1])
        target['dataset_sample_id'] = offset + local


@DATASETS.register_module()
class ChainDataset(_ChainDataset):
    def __init__(self, datasets):
        for di in datasets:
            assert isinstance(di, _IterableDataset)
        super().__init__(datasets)


@DATASETS.register_module()
class RepeatDataset(_Dataset):
    def __init__(self, dataset, times):
        self.dataset = dataset
        self.times = times
        self._ori_len = len(self.dataset)

    def __len__(self):
        """Length after repetition."""
        return self.times * self._ori_len
    
    def __getitem__(self, idx):
        return self.dataset[idx % self._ori_len]

def _concat_wrapper_dprefix(cfg, default_args=None, ref_cfg=None):

    ann_files = cfg['ann_file']
    data_prefixs = cfg.get('data_prefix', None)

    assert len(ann_files) == len(data_prefixs) , f'{cfg}'

    datasets = []
    for di, (ann_f, data_prefix) in enumerate(zip(ann_files, data_prefixs)):
        data_cfg = copy.deepcopy(cfg)
        data_cfg['ann_file'] = ann_f
        data_cfg['data_prefix'] = data_prefix

        dataset = build_dataset(data_cfg, default_args=default_args, ref_cfg=ref_cfg)
        datasets.append(dataset)

    return ConcatDataset(datasets)


def _concat_wrapper_t5(cfg, default_args=None, ref_cfg=None):

    ann_files = cfg['ann_file']
    embed_files = cfg.get('embed_file', None)

    assert len(ann_files) == len(embed_files) , f'{cfg}'

    datasets = []
    for di, (ann_f, embed_file) in enumerate(zip(ann_files, embed_files)):
        data_cfg = copy.deepcopy(cfg)
        data_cfg['ann_file'] = ann_f
        data_cfg['embed_file'] = embed_file

        dataset = build_dataset(data_cfg, default_args=default_args, ref_cfg=ref_cfg)
        datasets.append(dataset)

    return ConcatDataset(datasets)

def _concat_wrapper(cfg, default_args=None, ref_cfg=None):

    ann_files = cfg['ann_file']
    img_prefixs = cfg.get('img_prefix', None)

    assert len(ann_files) == len(img_prefixs) , f'{cfg}'

    datasets = []
    for di, (ann_f, img_prefix) in enumerate(zip(ann_files, img_prefixs)):
        
        data_cfg = copy.deepcopy(cfg)
        data_cfg['ann_file'] = ann_f
        data_cfg['img_prefix'] = img_prefix

        dataset = build_dataset(data_cfg, default_args=default_args, ref_cfg=ref_cfg)
        datasets.append(dataset)

    return ConcatDataset(datasets)


def get_simple_ref_cfg(cfg):
    # remove `data` `model` 

    if cfg is None:
        return cfg

    remove_keys = ['data', 'model', 'generation', 'train_cfg']

    flag = False
    for key in remove_keys:
        if key in cfg:
            flag = True

    if flag:
        simplified_cfg = copy.deepcopy(cfg)
        for key in remove_keys:
            simplified_cfg.pop(key, None)
        return simplified_cfg
    else:
        return cfg


# ***************************************************************************
# builder funtions



call_cnt = 0
last_time = None

def build_dataset(cfg, default_args=None, ref_cfg=None):
    ref_cfg = get_simple_ref_cfg(ref_cfg)

    # ************************************************************
    # ** debug code
    global call_cnt
    global last_time
    call_cnt += 1
    if last_time is None:
        past_time = 0.0
        curr_time = time.time()
        last_time = curr_time
    else:
        curr_time = time.time()
        past_time = curr_time - last_time
        last_time = curr_time
    rank, world_size = get_dist_info()
    if os.environ.get('KAIROS_DEBUG_BUILD_DATASET') == '1':
        print(rank, '||', call_cnt, get_cpu_memory_info(), '{:0.3f}'.format(past_time), flush=True)
    # ** debug code
    # ************************************************************

    if isinstance(cfg, (list, tuple)) and not cfg['type'].startswith('AD_'):
        dataset = ConcatDataset([build_dataset(c, default_args=default_args, ref_cfg=ref_cfg) for c in cfg])
    elif cfg['type'] == 'ConcatDataset':
        dataset = ConcatDataset([build_dataset(c, default_args=default_args, ref_cfg=ref_cfg) for c in cfg['datasets']])
    elif cfg['type'] == 'HeterogeneousConcatDataset':
        dataset = HeterogeneousConcatDataset(
            datasets=[build_dataset(c, default_args=default_args, ref_cfg=ref_cfg) for c in cfg['datasets']],
            dataset_names=cfg.get('dataset_names'),
        )
    elif cfg['type'] == 'ChainDataset':
        dataset = ChainDataset([build_dataset(c, default_args=default_args, ref_cfg=ref_cfg) for c in cfg['datasets']])
    elif cfg['type'] == 'RepeatDataset':
        # recommend convert `RepeatDataset` -> `repeat_times`
        dataset = RepeatDataset(
                dataset=build_dataset(cfg['dataset'], default_args=default_args, ref_cfg=ref_cfg),
                times=cfg['times']
        )
    elif isinstance(cfg.get('ann_file', None), (list, tuple)) and cfg.get('embed_file', None) is not None:
        dataset = _concat_wrapper_t5(cfg, default_args=default_args, ref_cfg=ref_cfg)
    elif isinstance(cfg.get('ann_file', None), (list, tuple)) and cfg.get('data_prefix', None) is not None:
        dataset = _concat_wrapper_dprefix(cfg, default_args=default_args, ref_cfg=ref_cfg)
    elif isinstance(cfg.get('ann_file', None), (list, tuple)) and cfg.get('img_prefix', None) is not None:
        # cfg.img_prefix is None -> web-dataset, directly build from multi ann-files,
        dataset = _concat_wrapper(cfg, default_args=default_args, ref_cfg=ref_cfg)
    else:
        repeat_times = cfg.pop('repeat_times', 1)

        # replace predefine str -> predefine values
        for pre_define_key in PREDEFINE_KEYS:
            pre_define_val_str = cfg.get(pre_define_key, None)
            if isinstance(pre_define_val_str, str):
                assert pre_define_val_str in ref_cfg, '{} not in ref_cfg'.format(pre_define_val_str)
                if pre_define_key == 'pipeline':
                    # avoid init pipeline multi times
                    if not callable(ref_cfg[pre_define_val_str]):
                        ref_cfg[pre_define_val_str] = build_data_pipeline(ref_cfg[pre_define_val_str])
                    cfg[pre_define_key] = ref_cfg[pre_define_val_str]
                else:
                    cfg[pre_define_key] = ref_cfg[pre_define_val_str]
        
        if 'ann_file' not in cfg:
            cfg['ref_cfg'] = ref_cfg

        dataset = DATASETS.build(cfg=cfg, default_args=default_args)

        # simple wrappers for repeat; same as `RepeatDataset` 
        if repeat_times > 1:
            if not isinstance(dataset, torch.utils.data.IterableDataset):
                dataset = RepeatDataset(
                    dataset=dataset,
                    times=repeat_times,
                )
            else:
                # if dataset is IterableDataset, no need to repeat
                # cause it is stream-dataset
                warnings.warn('Try repeat IterableDataset, Skip it') 

    return dataset


def build_data_pipeline(cfg):
    raise NotImplementedError('string-configured data pipelines are not part of this release')


def build_data_collator(cfg):

    data_collator = DATACOLLATORS.build(cfg)
    
    return data_collator

