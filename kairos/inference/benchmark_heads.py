# SPDX-License-Identifier: Apache-2.0
"""Native benchmark banks. Parameter names preserve the released checkpoint layout.

Banks are constructed explicitly before strict loading; no import hooks, legacy
weight expansion, training source paths or runtime class patches are required.
"""
import copy
from torch import nn

HEADS = ('robocasa50', 'libero', 'libero_plus', 'robotwin', 'robodojo', 'simple')
SOURCES = {
    'robocasa50_original_success': 'robocasa50',
    'libero_published': 'libero', 'libero_plus': 'libero_plus',
    'robotwin_fastwam_unified': 'robotwin',
    'robotwin_sim': 'robotwin', 'robodojo': 'robodojo',
}

def route_source(source):
    if source in SOURCES:
        return SOURCES[source]
    if isinstance(source, str) and source.startswith('simple_'):
        return 'simple'
    raise ValueError(f'Unregistered action-head source: {source!r}')

class BenchmarkHead(nn.Linear):
    """Keep released anchor names; predict only with the selected benchmark bank."""
    def __init__(self, source):
        super().__init__(source.in_features, source.out_features,
                         bias=source.bias is not None,
                         device=source.weight.device, dtype=source.weight.dtype)
        self.weight = source.weight
        self.bias = source.bias
        self.benchmark_heads = nn.ModuleDict({name: copy.deepcopy(source) for name in HEADS})
        self.active = None

    def select(self, name):
        if name not in self.benchmark_heads:
            raise ValueError(f'Unknown benchmark head {name!r}; expected {HEADS}')
        self.active = name
        for encoder in getattr(self, "_input_banks", ()):
            encoder.active = name

    def forward(self, x):
        if self.active is None:
            raise RuntimeError('Select a benchmark explicitly before UAS prediction')
        return self.benchmark_heads[self.active](x)

class BenchmarkEncoder(nn.Module):
    def __init__(self, source):
        super().__init__()
        # Preserve legacy names AND parameter order; no additional anchor prefix.
        for name, p in source._parameters.items(): self.register_parameter(name, p)
        for name, b in source._buffers.items(): self.register_buffer(name, b)
        for name, m in source._modules.items(): self.add_module(name, m)
        self.benchmark_encoders = nn.ModuleDict({n: copy.deepcopy(source) for n in HEADS})
        self.active = None
    def forward(self, *args, **kwargs):
        if self.active not in HEADS:
            raise RuntimeError('Explicit benchmark selection required for input encoders')
        return self.benchmark_encoders[self.active](*args, **kwargs)


def attach_benchmark_banks(action):
    if not action.is_action_model or action.ffn_mode != "dual":
        raise ValueError("Benchmark banks require a dual action DiT")
    if not isinstance(action.head_real, BenchmarkHead):
        action.head_real = BenchmarkHead(action.head_real)
    for field in ("action_encoder_real", "proprio_encoder"):
        if not isinstance(getattr(action, field), BenchmarkEncoder):
            setattr(action, field, BenchmarkEncoder(getattr(action, field)))
    object.__setattr__(action.head_real, "_input_banks",
                       (action.action_encoder_real, action.proprio_encoder))
    return action.head_real
