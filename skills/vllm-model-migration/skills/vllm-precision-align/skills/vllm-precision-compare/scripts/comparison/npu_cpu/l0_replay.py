"""选择现场模块的 CPU 参考，同一门控 MLP 的独立与嵌套调用共用权重绑定。"""
from .l0_data import arguments
from .l0_modules import forward as native_forward
from .qwen3.graph import Replay as DecoderReplay, TYPES
from .upstream.mlp import MissingFramework, Replay as PackedMLP


class ModuleReplay:
    def __init__(self, capture, size, torch):
        self.torch = torch
        self.packed = PackedMLP(capture, size, torch)
        self.decoder = DecoderReplay(capture, size, torch, self.packed_forward)

    def packed_forward(self, row, *args, **kwargs):
        try:
            return self.packed.compute(row, *args, **kwargs)
        except MissingFramework as error:
            if row['reference_hint']['kind'] != 'qwen3.v1' or TYPES.get(row['module_type']) != 'mlp':
                raise
            value = self.decoder.compute(row, *args, **kwargs)
            return value, {'basis': 'qwen3_same_input_cpu_v1', 'fallback_reason': str(error)}

    def forward(self, row):
        if row['reference_hint']['kind'] in ('graph.rms','graph.state'):
            from .aclgraph.replay import module
            return module(row,self.torch)
        if 'upstream_mlp' in row:
            args, kwargs = arguments(row, self.torch)
            return self.packed_forward(row, *args, **kwargs)
        if row['reference_hint']['kind'] == 'qwen3.v1':
            return self.decoder.forward(row)
        return native_forward(row, self.torch)
