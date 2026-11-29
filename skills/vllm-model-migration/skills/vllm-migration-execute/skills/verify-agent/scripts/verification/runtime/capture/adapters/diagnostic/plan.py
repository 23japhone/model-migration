"""在打开采集窗口前核验 NPU 层级及失败模块选择器。"""
import re

from ..alignment.plan import validate_context


def target_key(item):
    if set(item) != {'module_path','occurrence','rank','input_sha256'}:
        raise ValueError('L1 模块选择器字段无效')
    if not isinstance(item['module_path'],str) or not item['module_path']:
        raise ValueError('L1 缺少模块路径')
    if any(type(item[k]) is not int or item[k] < 0 for k in ('rank','occurrence')):
        raise ValueError('L1 的 rank 或调用序号无效')
    if not re.fullmatch('[0-9a-f]{64}',item['input_sha256']):
        raise ValueError('L1 缺少原调用输入摘要')
    return item['rank'],item['module_path'],item['occurrence']


def validate(plan):
    validate_context(plan)
    items = plan['targets']
    if plan['level'] not in ('L0','L1') or not isinstance(items,list) or bool(items) != (plan['level']=='L1'):
        raise ValueError('L0 无目标，L1 必须选中已失败模块')
    keys = [target_key(item) for item in items]
    if len(keys) != len(set(keys)) or any(k[0] >= plan['topology']['npu']['tp_size'] for k in keys):
        raise ValueError('模块选择重复或 rank 超出范围')
