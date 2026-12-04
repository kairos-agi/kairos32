import os
import psutil
import time

import torch


def get_cpu_memory_info(pid=None):
    if pid is None:
        pid = os.getpid()
    mem = psutil.Process(pid).memory_info()
    mem_info = dict()
    # for key in ['rss', 'vms', 'shared', 'text', 'lib', 'data', 'dirty']:
    for key in ['rss', 'vms', 'text', 'data', 'dirty']:
        val = getattr(mem, key) / (1024 ** 3)
        mem_info[key] = '{:0.3f}'.format(val)
    return mem_info


def get_cuda_memory_info(pid=None):
    device = torch.cuda.current_device()
    gpu_properties = torch.cuda.get_device_properties(device)
    total_memory = gpu_properties.total_memory / (1024 ** 3)
    allocated_memory = torch.cuda.memory_allocated() / (1024 ** 3)
    available_memory = total_memory - allocated_memory

    return [allocated_memory, available_memory, total_memory]


