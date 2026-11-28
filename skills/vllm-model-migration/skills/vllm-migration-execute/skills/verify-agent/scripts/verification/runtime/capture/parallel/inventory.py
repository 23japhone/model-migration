"""按实际接受第一个输出的调度合并每个 rank 的模块清单，不阻断 Token 测量。"""
from ....evidence import read_bound, write_json
from ..adapters.alignment.linear_inventory import combine
from ..adapters.state import read
from ..tensors import file_ref


def capture(folder, entries, ready):
    if not entries:
        return {}
    try:
        target, = [e for e, _ in entries if e['output_index'] == 0]
        paths = [folder / f"rank{m['rank']}" / 'observed-inventory.json' for m in ready['rank_workers']]
        return publish(folder, paths, target)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return {'inventory_unavailable':str(error)}


def single(folder, handoff):
    path = folder / 'observed-rank0-inventory.json'
    if not path.exists():
        return {}
    try:
        member, = read_bound(handoff['device_mapping'])['devices']
        if member['visible_index'] != 0:
            raise ValueError('单卡调用清单缺少部署确认的设备映射')
        topology = {'tp_size':1, 'devices':[str(member['physical_id'])]}
        return {**publish(folder, [path], read(folder/'accepted-0.json')), 'topology':topology}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return {'inventory_unavailable':str(error)}


def publish(folder, paths, target):
    records, refs = [], []
    for rank, path in enumerate(paths):
        row = read(path)
        if (row['rank'],row['world_size'],row['internal_id'],row['forward_id']) != (
                rank, len(paths), target['internal_id'], target['forward_id']):
            raise ValueError(f'rank{rank} 的模块清单未绑定同一实际出词前向')
        refs.append(file_ref(path, folder))
        records.append(row)
    versions = records[0]['versions']
    if any(r['versions'] != versions for r in records):
        raise ValueError('TP 进程间的版本不同')
    calls, gaps = combine(records)
    path = folder / 'observed-inventory.json'
    write_json(path, {'versions':versions, 'hardware':'npu', 'calls':calls,
                     'uncovered':gaps, 'rank_evidence':refs, 'forward_id':target['forward_id']})
    return {'observed_inventory':file_ref(path, folder)}
