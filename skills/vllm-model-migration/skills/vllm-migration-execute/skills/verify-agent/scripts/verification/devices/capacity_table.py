"""从 910B 和 Atlas A3 已知布局读取 HBM 与进程，拒绝不完整或矛盾的表。"""
import re

from device_contract import require


def cells(raw):
    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r'[+\-=]+', line):
            continue
        require(line.startswith('|') and line.endswith('|'), '未知 npu-smi 表格行')
        rows.append([part.strip() for part in line[1:-1].split('|')])
    return rows


def memory_row(row, device):
    require(re.fullmatch(r'[\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.\d', row[1]), '未知 Bus-Id 布局')
    match = re.fullmatch(r'\d+(?:\.\d+)?\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)', row[2])
    require(match is not None, 'HBM 容量缺失或布局未知')
    used, total = map(int, match.groups())
    require(0 <= used <= total and total > 0, 'HBM 容量数值无效')
    return {'id': device, 'total_bytes': total * 1048576, 'free_bytes': (total - used) * 1048576}


def chip_identity(npu, raw, a3):
    if not a3:
        require(raw == '0', '容量观察需要 910B 整卡的 Chip 0')
        return (npu, 0), npu
    match = re.fullmatch(r'([01])\s+(\d+)', raw)
    require(match is not None, 'A3 容量行缺少有效的 Chip 与 Phy-ID')
    return (npu, int(match[1])), int(match[2])


def device_rows(rows, a3):
    require(len(rows) % 2 == 0 and bool(rows), '设备容量行不完整')
    family = r'Ascend\s*910' if a3 else r'910B\w*'
    devices, mapping = {}, {}
    for title, memory in zip(rows[::2], rows[1::2]):
        require(len(title) == len(memory) == 3, '未知 NPU 容量列')
        match = re.fullmatch(r'(\d+)\s+' + family, title[0])
        require(match is not None and title[1] == 'OK', '型号未知或 NPU 健康状态非 OK')
        key, physical = chip_identity(int(match[1]), memory[0], a3)
        require(physical not in devices and key not in mapping, '重复 NPU 容量行')
        devices[physical] = memory_row(memory, physical)
        mapping[key] = physical
    if a3:
        require(all((npu, 1 - chip) in mapping for npu, chip in mapping), 'A3 板卡缺少成对的 Chip 容量')
    return devices, mapping


def reported_process(row, mapping, a3):
    require(len(row) == (5 if a3 else 4), '未知 NPU 进程列')
    match = re.fullmatch(r'(\d+)\s+(\d+)', row[0])
    require(match is not None and row[1].isdecimal() and int(row[1]) > 0
            and bool(row[2]) and row[3].isdecimal(), '无法解析 NPU 计算进程行')
    if a3:
        require(row[4].isdecimal() or row[4] in ('NA', '-'), '无法解析容器内进程编号')
    npu, chip = int(match[1]), int(match[2])
    require((npu, chip) in mapping, '计算进程 NPU/Chip 不在容量表中')
    return npu, mapping[npu, chip]


def process_rows(rows, mapping, a3):
    occupied, busy, empty = set(), set(), set()
    for row in rows:
        clear = re.fullmatch(r'No running processes found in NPU (\d+)', row[0])
        if clear and len(row) == 1:
            npu = int(clear[1])
            require(npu not in empty, '重复空闲进程声明')
            empty.add(npu)
        else:
            npu, physical = reported_process(row, mapping, a3)
            occupied.add(physical)
            busy.add(npu)
    require(not busy & empty and busy | empty == {npu for npu, _ in mapping}, '进程表缺卡、越界或占用状态冲突')
    return occupied


def heading(row):
    return [re.sub(r'\s+', ' ', value) for value in row]


def parse(raw):
    rows = cells(raw)
    require(len(rows) >= 6 and len(rows[0]) == 1 and rows[0][0].startswith('npu-smi '), '未知 npu-smi 版本表头')
    require(heading(rows[1]) == ['NPU Name', 'Health', 'Power(W) Temp(C) Hugepages-Usage(page)'],
            '未知 NPU 名称表头')
    chip, *columns = heading(rows[2])
    require(chip in ('Chip', 'Chip Phy-ID')
            and columns == ['Bus-Id', 'AICore(%) Memory-Usage(MB) HBM-Usage(MB)'], '未知 HBM 表头或单位')
    a3 = chip == 'Chip Phy-ID'
    header = ['NPU Chip', 'Process id', 'Process name', 'Process memory(MB)']
    if a3:
        header.append('Process id in container')
    positions = [index for index, row in enumerate(rows) if heading(row) == header]
    require(len(positions) == 1, '缺少唯一的 NPU 进程表')
    split = positions[0]
    devices, mapping = device_rows(rows[3:split], a3)
    occupied = process_rows(rows[split + 1:], mapping, a3)
    return [{**devices[n], 'occupied': n in occupied} for n in sorted(devices)]
