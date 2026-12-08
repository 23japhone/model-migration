"""适配 910B 整卡及 Atlas A3 的双 Chip 映射，保留物理与逻辑身份。"""
import re

from device_contract import require
from ..runtime.command import run


def mapping_identity(line, a3):
    fields = line.split(maxsplit=4 if a3 else 3)
    require(len(fields) == (5 if a3 else 4), 'npu-smi 映射行不完整')
    npu, chip, logical = fields[:3]
    physical = fields[3] if a3 else npu
    name = fields[-1].strip()
    if logical == '-' and name.lower() == 'mcu':
        require(not a3 or physical == '-', 'A3 MCU 不能有可分配的 Phy-ID')
        return None
    family = r'Ascend\s*910' if a3 else r'Ascend\s*910B\w*'
    require(re.fullmatch(family, name) and chip in (('0', '1') if a3 else ('0',))
            and npu.isdecimal() and logical.isdecimal() and physical.isdecimal(), '不支持的 NPU/Chip 映射')
    return (int(npu), int(chip)), {'physical_id': int(physical), 'host_logical_id': int(logical)}


def mapping(raw):
    require('NPU ID' in raw and 'Chip Logic ID' in raw, '不支持的 npu-smi 映射表布局')
    a3 = 'Chip Phy-ID' in raw
    result = {}
    physical, logical = set(), set()
    for line in raw.splitlines():
        if not re.match(r'^\s*\d+\s', line):
            continue
        row = mapping_identity(line, a3)
        if row is None:
            continue
        key, device = row
        require(key not in result and device['physical_id'] not in physical and device['host_logical_id'] not in logical,
                '重复 NPU/Chip、物理或逻辑编号映射')
        result[key] = device
        physical.add(device['physical_id'])
        logical.add(device['host_logical_id'])
    require(bool(result), '未观察到可核对的 NPU/Chip 映射')
    return result


def processes(raw, inventory):
    require('Process id' in raw, '未知 npu-smi 进程布局')
    found = []
    for line in raw.split('Process id', 1)[1].splitlines()[1:]:
        if not re.match(r'^\|\s*\d', line):
            continue
        match = re.match(r'^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]+)\|', line)
        require(match is not None, '无法解析 NPU 计算进程行')
        key = (int(match[1]), int(match[2]))
        require(key in inventory, '计算进程 NPU/Chip 不在已核对的物理映射中')
        found.append({'device': inventory[key]['physical_id'], 'npu_id': key[0], 'chip_id': key[1],
                      'pid': int(match[3]), 'name': match[4].strip()})
    return found


def snapshot(attempt, label):
    devices = mapping(run(['npu-smi', 'info', '-m'], attempt / (label + '-mapping'), timeout=15))
    raw = run(['npu-smi', 'info'], attempt / label, timeout=15)
    return processes(raw, devices)
