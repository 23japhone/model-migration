"""只在实际 Qwen3Attention 父调用内保存模块；共享 RoPE 按动态父调用归属。"""
from ..diagnostic.gate import ModuleGate
from ..diagnostic.qwen3.capture import Capture
from ..diagnostic.qwen3.descriptors import MODEL
from ..diagnostic.reference import type_name


class AttentionCapture(Capture):
    def missing_boundaries(self, rows):
        observed = {r['module_path'] for r in rows}
        return [name for name, mod in self.model.named_modules()
                if type_name(mod) == MODEL+'Qwen3Attention' and name not in observed]


class AttentionGate(ModuleGate):
    wrap_root = False

    def __init__(self, rec, model):
        super().__init__(rec.target_plan, rec.folder, rec.rank, model, positions=rec.frame['positions'])
        if self.qwen is None or not is_14b(self.qwen.config):
            raise ValueError('专项要求单卡未量化 BF16 的 Qwen3-14B')
        self.qwen = AttentionCapture(model, self.qwen.config, self.qwen.positions)
        self.eligible = rec.coverage.original_forward
        self.inside = False

    def observe(self, side, native, processor, name, module, pid, module_input_output):
        outer = type_name(module) == MODEL+'Qwen3Attention'
        if outer and side == 'input':
            self.inside = True
        if self.inside:
            super().observe(side, native, processor, name, module, pid, module_input_output)
        if outer and side == 'output':
            self.inside = False


def is_14b(config):
    return [config[k] for k in ('num_hidden_layers','hidden_size','num_attention_heads',
                                'num_key_value_heads','head_dim','intermediate_size')] == [40,5120,40,8,128,17408]
