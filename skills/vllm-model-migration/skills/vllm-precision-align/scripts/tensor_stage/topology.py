"""在三遍计划中冻结双端实际 TP 成员，核对同侧历史、清单与预测的一致性。"""


class TopologyGap(ValueError):
    def __init__(self, topology):
        self.topology = topology
        gpu, npu = (topology[side]['tp_size'] for side in ('gpu', 'npu'))
        super().__init__(f'GPU TP={gpu}、NPU TP={npu}，当前张量比较要求两端 TP 大小一致')


def membership(value):
    count, devices = value['tp_size'], value['devices']
    if type(count) is not int or count < 1 or not isinstance(devices, list) or len(devices) != count:
        raise ValueError('TP 大小与物理设备列表不符')
    if not all(isinstance(device, str) and device.strip() for device in devices) or len(set(devices)) != count:
        raise ValueError('TP 物理设备须逐 rank 唯一标识')
    return {'tp_size': count, 'devices': devices}


def topology_sources(target, records, sources):
    candidates = {'npu': [], 'gpu': []}
    for side, record in records.items():
        candidates[side].append(record.get('topology'))
    model = target['model_identity']
    scopes = sources.find('tensor-scope-v1', model_identity=model)
    inventories = sources.find('tensor-inventory-v1', model_identity=model)
    priors = sources.find('tensor-plan-v1', model_identity=model, comparison=target['comparison'],
                         predictions=target['predictions'])
    for _, item in scopes or ([] if inventories else priors):
        for side in candidates:
            candidates[side].append(item.get('topology', {}).get(side))
    for _, item in inventories:
        candidates[item['hardware']].append(item.get('topology'))
    return candidates


def freeze(target, measurement, records, sources):
    if 'gpu_engine' in records['gpu']:
        target['gpu_engine'] = records['gpu']['gpu_engine']
    candidates = topology_sources(target, records, sources)
    replay_members_known = all(any(value is not None for value in values) for values in candidates.values())
    candidates['npu'].append(measurement.get('topology'))
    topology = {}
    for side, values in candidates.items():
        for value in values:
            if value is None:
                continue
            member = membership(value)
            if side in topology and member != topology[side]:
                raise ValueError(side + ' 已冻结的 TP 大小或物理设备顺序不一致')
            topology[side] = member
    if not any(member['tp_size'] > 1 for member in topology.values()):
        if replay_members_known:
            target['topology'] = topology
        return target
    if set(topology) != {'gpu', 'npu'}:
        raise ValueError('多卡 TP 张量对齐缺少另一端 TP 大小或物理设备清单')
    count = topology['npu']['tp_size']
    if count != topology['gpu']['tp_size']:
        raise TopologyGap(topology)
    target.pop('rank')
    target.update(topology=topology, ranks=list(range(count)))
    target['capture_mode']['world_size'] = count
    return target
