"""重读多 rank 采集索引。每个 worker 的错误仅影响其可以证明的范围。"""

from . import prediction
from ...evidence import bound
from .. import artifacts, native
from ..capture import READ_ERRORS
from ..contract import natural, text


def coverage(expected):
    return {'expected_slots': expected, 'verified_slots': 0, 'calls_with_io': 0, 'missing': [], 'issues': []}


def physical_member(index, origin, frame):
    workers = index.value.get('workers')
    if workers is None:
        if origin.get('device') != frame['device']:
            raise ValueError('worker 原始帧未绑定计划中的物理设备')
        return
    if not isinstance(workers, list) or len(workers) != frame['world_size']:
        raise ValueError('采集索引缺少逐卡 worker 记录')
    record = native.relative_json(index, workers[frame['rank']])
    expected = {'rank':frame['rank'], 'tp_rank':frame['rank'], 'world_size':frame['world_size'],
                'group_ranks':list(range(frame['world_size']))}
    if str(record['physical_id']) != frame['device'] or any(record.get(k) != v for k,v in expected.items()):
        raise ValueError('worker 成员记录与已采集的 rank、设备或进程组不同')


def open_member(index, entry, plan, expected, count, accepted):
    side = index.value['hardware']
    if entry.get('forward_id') != index.value['forward_id']:
        raise ValueError('worker forward_id 与 scheduler forward_id 不同')
    nested = entry['package']
    if not isinstance(nested, dict) or set(nested) != {'path','sha256'}:
        raise ValueError('rank 子包缺少相对路径与摘要')
    path = artifacts.tensor_path(index, nested)
    bundle = artifacts.package({'path': str(path), 'sha256': nested['sha256']}, side, plan, entry['rank'])
    for key in ('forward_id', 'evidence_kind', 'trace_id'):
        required = entry[key] if key == 'forward_id' else index.value[key]
        if bundle.value.get(key) != required:
            raise ValueError('worker 与采集索引不同：' + key)
    if 'native_index' not in bundle.value:
        raise ValueError('缺少该 rank 的原生执行索引')
    rows, issues = artifacts.index(bundle, expected)
    frame, origin = native.verify(bundle, plan.value, rows, issues)
    if origin is None or frame['internal_id'] != accepted['internal_id']:
        raise ValueError('worker 原始前向未绑定到已接受的请求')
    physical_member(index, origin, frame)
    if entry['rank'] == index.value['output_rank']:
        prediction.output(index, bundle, origin, accepted, plan.value)
    elif 'prediction' in bundle.value or 'prediction' in origin or origin.get('candidate') is not None:
        raise ValueError('非输出 rank 含有另一份采样预测')
    count['issues'].extend(issues)
    return (bundle, rows, count), (frame['internal_id'], frame['positions'], frame['input_ids'], frame['logits_indices'])


def entries(index, ranks, issues):
    rows = index.value['ranks']
    if not isinstance(rows, list):
        raise ValueError('缺少逐 rank 采集清单')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not natural(row.get('rank')) or row['rank'] not in ranks:
            issues.append('采集清单包含无效或计划外 rank')
            continue
        rank = row['rank']
        if rank in result:
            issues.append(f'rank {rank} 重复')
            result[rank] = None
        else:
            result[rank] = row
    return result


def header(index, side, plan):
    if 'topology' in index.value and index.value['topology'] != plan.value['topology'][side]:
        raise ValueError('采集包拓扑与计划不一致')
    text(index.value.get('trace_id'), 'trace_id')
    text(index.value.get('evidence_kind'), 'evidence_kind')
    return prediction.check_global(index, len(plan.value['ranks']))


def open_side(source, side, plan, expected):
    index = bound(source)
    artifacts.check_identity(index, side, plan, 'tensor-capture-package-v2')
    ranks = plan.value['ranks']
    total = coverage(len(expected) * len(ranks))
    if index.value.get('status', 'complete') not in ('complete','completed'):
        total['issues'].append('采集端报告本次采集不完整')
    members, targets = {}, {}
    total['ranks'] = {rank: coverage(len(expected)) for rank in ranks}
    total['global_prediction_verified'] = False
    try:
        accepted = header(index, side, plan)
        indexed = entries(index, ranks, total['issues'])
    except READ_ERRORS as error:
        total['issues'].append(str(error))
        return index, members, total
    for rank, count in total['ranks'].items():
        try:
            entry = indexed.get(rank)
            if entry is None:
                raise ValueError(f'缺少唯一的 rank {rank} 子包')
            members[rank], target = open_member(index, entry, plan, expected, count, accepted)
            targets[rank] = target
            count['device'] = plan.value['topology'][side]['devices'][rank]
        except READ_ERRORS as error:
            count['issues'].append(str(error))
    anchor = targets.get(index.value['output_rank'])
    for rank, target in targets.items():
        if target != anchor:
            total['ranks'][rank]['issues'].append('TP worker 没有证明与实际输出相同的引擎请求和前向输入行')
            del members[rank]
    total['global_prediction_verified'] = anchor is not None
    return index, members, total


def consolidate(capture):
    index, members, total = capture
    for rank, count in total['ranks'].items():
        for field in ('verified_slots','calls_with_io'):
            total[field] += count[field]
        total['missing'].extend({'rank':rank, **row} for row in count['missing'])
        total['issues'].extend(f'rank {rank}：{issue}' for issue in count['issues'])
    total['physical_devices'] = {str(rank): info['device'] for rank, info in total['ranks'].items() if 'device' in info}
    total['ranks'] = {str(rank):count for rank,count in total['ranks'].items()}
