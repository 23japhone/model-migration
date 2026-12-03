"""只允许固定 prompt 的单卡前向注意力专项。"""
from ..alignment.plan import validate_context

FORMAT = 'qwen3-attention-replay-plan-v1'


def validate(plan):
    validate_context(plan)
    if plan['level'] != 'L0' or plan['targets'] != [] or 'ranks' in plan:
        raise ValueError('专项只支持单卡 L0 attention')
    if plan['topology']['npu']['tp_size'] != 1 or len(plan['topology']['npu']['devices']) != 1:
        raise ValueError('专项需要唯一的 NPU')
