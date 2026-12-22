"""从搬运包重新核实 GPU 混批及成员进出，绑定每个接受步的实际采样行。"""
from migration_contracts.packed_batch import layout
from .cuda_graph.timeline import ordered_frames


def verify(record, root, devices, request, read):
    if 'batch_forwards' not in record:
        if record.get('workload_mode') == 'mixed' or 'membership_changed' in record:
            raise ValueError('GPU 混批标记缺少逐 rank 物理前向')
        return
    native = {step['forward_id']: step for step in record['native_forwards']}
    previous = None
    changed = shared = False
    seen = set()
    tokens = record['prompt_token_ids'] + record['output_token_ids']
    cursor = 0
    frames = ordered_frames(root, record['batch_forwards'], devices, seen, read)
    for fid, rows in frames:
        first = rows[0]
        if (first['trace_id'], first['internal_id']) != request:
            raise ValueError('GPU 混批证据引用了其他请求的前向')
        cursor = verify_inputs(first, cursor, tokens)
        verify_ranks(root, rows, devices, native.pop(fid, None), fid, read)
        members = set(first['batch_members'])
        shared |= len(members) > 1
        changed |= previous is not None and previous != members
        previous = members
    if native or cursor != len(tokens) - 1:
        raise ValueError('GPU 混批物理前向未覆盖完整输入和接受记录')
    if record['workload_mode'] != ('mixed' if shared else 'single_request') or record['membership_changed'] is not changed:
        raise ValueError('GPU 混批或成员变化标记与实际前向不同')


def verify_inputs(frame, cursor, tokens):
    end = cursor + len(frame['positions'])
    if frame['positions'] != list(range(cursor, end)) or frame['input_ids'] != tokens[cursor:end]:
        raise ValueError('GPU 混批前向的输入不是实际接受前文')
    return end


def verify_ranks(root, rows, devices, accepted, fid, read):
    expected = layout(rows[0])
    for rank, (frame, device) in enumerate(zip(rows, devices)):
        if (frame['rank'], frame['device'], frame['forward_id']) != (rank, device, fid) or layout(frame) != expected:
            raise ValueError('GPU 跨 rank 批次身份或布局不同')
        if accepted is not None:
            refs = accepted['ranks']
            if len(refs) != len(devices) or not refs[rank]:
                raise ValueError('GPU 混批采样缺少实际 rank')
            output, _ = read(root, refs[rank], set())
            if layout(output) != expected:
                raise ValueError('GPU 接受步的采样行与物理前向不同')
