"""核验单个 worker 的槽位文件、张量原件和调用执行序号。"""
import pickle

from . import artifacts

READ_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, IndexError, EOFError, pickle.UnpicklingError)


def missing(row, call, slot, reason):
    row['missing'].append({'call': call, 'slot': slot, 'reason': str(reason)})


def record_coverage(coverage, key, issue):
    if issue:
        missing(coverage, *key, issue)
    else:
        coverage['verified_slots'] += 1


def capture_call(capture, call, torch):
    bundle, rows, coverage = capture
    values, sources, ordinals = {}, {}, set()
    for slot in call['slots']:
        key = (call['id'], slot['id'])
        item = rows.get(key)
        if item is None:
            missing(coverage, *key, '缺少唯一张量文件')
            continue
        try:
            if torch is None:
                raise ValueError('本地缺少用于校验原生张量的 PyTorch')
            values[slot['id']] = artifacts.verified(bundle, item, slot, torch)
            fields = ('fp8_scaled', 'fp8_scale', 'path', 'sha256', 'shape', 'dtype', 'layout', 'original_shape', 'capture_slice', 'argument', 'native_name', 'logical_partition')
            sources[slot['id']] = {k: item[k] for k in fields if k in item}
            if type(item.get('ordinal')) is int and item['ordinal'] >= 0:
                ordinals.add(item['ordinal'])
            issue = values[slot['id']].scale_issue
            record_coverage(coverage, key, issue)
        except READ_ERRORS as error:
            missing(coverage, *key, error)
    roles = {slot['role'] for slot in call['slots'] if slot['id'] in values}
    if 'input' in roles and 'output' in roles:
        coverage['calls_with_io'] += 1
    if len(ordinals) > 1:
        coverage['issues'].append(call['id'] + ' 的张量归属多个执行序号')
        values.clear()
    return values, sources, next(iter(ordinals)) if len(ordinals) == 1 else None
