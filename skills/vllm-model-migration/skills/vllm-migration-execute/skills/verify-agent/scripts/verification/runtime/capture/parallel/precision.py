"""把单题预测和定点采集绑定到经租约复核的 TP worker 与调度时间线。"""
from pathlib import Path

from ..adapters.state import read
from ..tensors import file_ref
from .frames import observed
from .receipt import scheduled_entries


def verify_workers(ready, profile):
    workers = ready['rank_workers']
    size = len(workers)
    if ready.get('service_errors'):
        raise ValueError('；'.join(ready['service_errors']))
    if size < 2 or ready.get('output_rank') != 0:
        raise ValueError('定点采集缺少已核实的 TP 输出 rank')
    mode = ready.get('mode', workers[0].get('mode'))
    if mode not in ('eager','aclgraph'):
        raise ValueError('TP 定点采集缺少支持的实际 worker 模式')
    for rank, member in enumerate(workers):
        expected = dict(rank=rank, world_size=size, group_ranks=list(range(size)),
                        synchronous=ready.get('continuous_batching', {}).get('scheduling_mode') != 'async',
                        mode=mode, vocab_size=ready['vocab_size'])
        if member.get(profile) is not True or any(member.get(k) != v for k,v in expected.items()):
            raise ValueError(f'rank{rank} 未确认支持纯 TP 同步 Eager 单题采集')


def topology(ready):
    return {'tp_size': len(ready['rank_workers']),
            'devices': [str(m['physical_id']) for m in ready['rank_workers']]}


def relative_ref(path, root):
    ref = file_ref(path, root)
    return {**ref, 'path': str(path.relative_to(root))}


def timeline(folder, intent, ready, mapped, tokens, *, target_index=None):
    errors = list(folder.rglob('error-*.json')) + list(folder.glob('cache-schedule-error.json'))
    if errors:
        raise ValueError(read(errors[0])['error'])
    entries = list(scheduled_entries(folder, mapped, tokens, intent))
    ids = {entry['forward_id'] for entry, _ in entries}
    expected_dirs = {f"rank{m['rank']}" for m in ready['rank_workers']}
    if {p.name for p in folder.glob('rank*') if p.is_dir()} != expected_dirs:
        raise ValueError('请求内的 rank 目录与已核实的 worker 不符')
    for worker in ready['rank_workers']:
        directory = folder / f"rank{worker['rank']}"
        verify_worker_files(directory, ids, worker['rank'] == ready['output_rank'], len(tokens))
        for entry, dispatch in entries:
            frame = observed(directory, dispatch, worker, entry['input_ids'])
            if frame.get('profile') != intent['profile']:
                raise ValueError(f"{directory.name} 的前向采集模式不同")
            if target_index is not None and bool(frame.get('targeted')) != (entry['output_index'] == target_index):
                raise ValueError(f"{directory.name} 的定点窗口没有唯一对应目标出词前向")
            verify_output_row(worker, ready, directory, entry, frame, dispatch)
    return entries


def verify_worker_files(directory, ids, output, count):
    for prefix in ('begin-', 'end-'):
        if {p.stem[len(prefix):] for p in directory.glob(prefix + '*.json')} != ids:
            raise ValueError(f"{directory.name} 的前向与调度集合不一致")
    expected = {f'prediction-{i}.json' for i in range(count)} if output else set()
    if {p.name for p in directory.glob('prediction-*.json')} != expected:
        raise ValueError(f"{directory.name} 的预测文件与输出 rank 和实际 token 数不符")


def verify_output_row(worker, ready, directory, entry, frame, dispatch):
    index = entry['output_index']
    if index is None:
        return
    if frame['logits_indices'] != [dispatch['count'] - 1]:
        raise ValueError(f"{directory.name} 的选词行不对应有效前文")
    if worker['rank'] == ready['output_rank']:
        row = read(directory / f'prediction-{index}.json')
        fields = ('rank','dispatch','positions','input_ids','logits_indices','forward_id','internal_id','output_index')
        if any(row[key] != frame[key] for key in fields) or row['candidate'] != entry['token_id']:
            raise ValueError('输出 rank 的采样行与实际前向/引擎接受事件不同')


def verify_vector_files(folder, output_dir, refs):
    expected = {output_dir / r['path'] for r in refs}
    if set(folder.rglob('*.bin')) != expected:
        raise ValueError('全词表向量与实际输出 rank 的文件集合不一致')


def qualify_prediction(value, directory):
    return {**value, 'path': str(Path(directory.name) / value['path'])}
