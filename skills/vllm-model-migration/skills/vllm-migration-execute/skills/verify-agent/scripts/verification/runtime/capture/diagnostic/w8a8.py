"""Attach W8A8 TP communication operands to the authorized L1 call."""
from migration_contracts.w8a8_tp import TARGET


def seal_peer(row, identity, directory, plan, forward, locate, check_input):
    if identity not in plan.get('w8a8_peers', []) or 'w8a8' not in row:
        raise ValueError('未绑定 L0 的 W8A8 通信同伴')
    check_input(row)
    projected = {name:row[name] for name in (*TARGET, 'w8a8','output','execution') if name in row}
    return {**locate(projected, directory, output=True), 'w8a8_peer':True, 'forward_id':forward}


def attach(plan, modules):
    if not plan.get('w8a8_peers'):
        return modules
    expected = {(p['module_path'],p['occurrence']) for p in plan['w8a8_peers']}
    groups = {}
    targets = []
    for row in modules:
        key = row['module_path'], row['occurrence']
        if 'w8a8' in row and key in expected:
            groups.setdefault(key, []).append(project(row))
        if not row.get('w8a8_peer'):
            targets.append(row)
    attached = set()
    for row in sorted(targets, key=lambda item:item['rank']):
        key = row['module_path'], row['occurrence']
        if key in groups and key not in attached and 'w8a8' in row:
            row['w8a8_collective_peers'] = sorted(groups[key], key=lambda peer:peer['rank'])
            attached.add(key)
    return targets


def project(row):
    call = row['w8a8']
    mm = call.get('matmul') or {}
    evidence = {name:call[name] for name in ('tp','mode','graph','collective','collective_issue','issue') if name in call}
    evidence['matmul'] = {name:mm[name] for name in ('output','execution') if name in mm}
    return {**{name:row[name] for name in (*TARGET,'forward_id','output','execution') if name in row}, 'w8a8':evidence}
