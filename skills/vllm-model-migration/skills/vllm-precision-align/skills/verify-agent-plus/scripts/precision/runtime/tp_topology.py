"""从部署命令、可见设备顺序和实测计算进程提取单机纯 TP 拓扑。"""
from device_contract import pure_tp_command


def observed(snapshot, command):
    mapping = snapshot.get('device_mapping', {}).get('devices', [])
    if not mapping or not command:
        return None
    rows = sorted(mapping, key=lambda row: row['visible_index'])
    devices = [row['physical_id'] for row in rows]
    active = {worker['device'] for worker in snapshot.get('npu_processes', [])}
    indexes = [row['visible_index'] for row in rows]
    if indexes != list(range(len(rows))) or active != set(devices) or len(set(devices)) != len(rows):
        return None
    if pure_tp_command(command, len(rows)):
        return {'tp_size': len(rows), 'devices': list(map(str, devices))}
    return None
