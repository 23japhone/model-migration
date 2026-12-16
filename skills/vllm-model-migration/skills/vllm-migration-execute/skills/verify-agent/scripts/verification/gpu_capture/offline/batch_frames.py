"""逐 rank 核对全部物理前向，包含尚未出词的分块 prefill。"""
from migration_contracts.packed_batch import layout
from .package import read, ref


def history(folder, options):
    previous = None
    shared = changed = False
    events = []
    ranks = range(len(options['devices']))
    inventories = [{p.name for p in (folder/f'rank-{i}').glob('forward-*.json')} for i in ranks]
    if not inventories[0] or any(items != inventories[0] for items in inventories):
        raise ValueError('GPU 各 rank 的批次前向清单不完整')
    frames = sorted((read(folder/'rank-0'/name) for name in inventories[0]), key=lambda f: f['forward_index'])
    for index, frame in enumerate(frames):
        if frame['forward_index'] != index or frame['trace_id'] != options['trace_id']:
            raise ValueError('GPU 物理前向串题或次序不完整')
        refs = rank_layout(folder, frame, options)
        members = set(frame['batch_members'])
        shared |= len(members) > 1
        changed |= previous is not None and previous != members
        previous = members
        events.append({'forward_id':frame['forward_id'],'ranks':refs})
    return {'workload_mode':'mixed' if shared else 'single_request', 'membership_changed':changed, 'batch_forwards':events}


def rank_layout(folder, frame, options):
    expected = layout(frame)
    refs = []
    for rank, device in enumerate(options['devices']):
        path = folder / f'rank-{rank}' / ('forward-'+frame['forward_id']+'.json')
        other = read(path)
        if (other['rank'], other['device']) != (rank, device) or layout(other) != expected:
            raise ValueError('GPU 各 rank 的实际批次布局不同')
        refs.append(ref(path,folder))
    return refs
