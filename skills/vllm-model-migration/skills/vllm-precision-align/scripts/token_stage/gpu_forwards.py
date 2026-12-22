"""重读可搬运 GPU 二遍原件，按实际调度与 TP 成员核验每步唯一的全词表输出。"""
from pathlib import Path

from alignment.evidence import bound, digest
from alignment.request import fields
from .cuda_graph import timeline
from . import batch_history
from .transfer import local_ref


def token_ids(values):
    return isinstance(values,list) and all(type(item) is int and item >= 0 for item in values)


def devices(record):
    topology = record['topology']
    size, ids = topology['tp_size'], topology['devices']
    if type(size) is not int or size < 1 or not isinstance(ids,list) or len(ids) != size:
        raise ValueError('GPU 预测拓扑与物理设备数不同')
    if not all(isinstance(item,str) and item.strip() for item in ids) or len(set(ids)) != size:
        raise ValueError('GPU TP 物理设备未逐 rank 唯一标识')
    return ids


def open_json(root, item, seen):
    ref = local_ref(item,root,portable=True)
    path = Path(ref['path'])
    if path in seen:
        raise ValueError('GPU 多次接受、前向或输出重复引用同一个文件')
    seen.add(path)
    return bound(ref), path


def vector_ref(folder, value):
    fields(value, ('path','sha256','dtype','size'))
    ref = local_ref({key:value[key] for key in ('path','sha256')},folder,portable=True)
    return {**value, **ref}


def verify_output(record, index, observed, frame_folder, root, seen):
    if type(observed['token_id']) is not int or observed['token_id'] != record['output_token_ids'][index]:
        raise ValueError('GPU 输出 rank 的采样与实际接受 Token 不符')
    widths = {'float16':2, 'bfloat16':2, 'float32':4, 'float64':8}
    sizes = []
    for key in ('raw_logits','processed_probs'):
        original = vector_ref(frame_folder,observed[key])
        exported = vector_ref(root, record[key][index])
        if exported != original:
            raise ValueError('GPU 全词表记录未绑定到输出 rank 的同一份预测文件')
        size = original['size']
        path = Path(original['path'])
        if type(size) is not int or size < 1 or original['dtype'] not in widths:
            raise ValueError('GPU 原始预测向量的 dtype 或词表大小无效')
        if path in seen or path.stat().st_size != size * widths[original['dtype']] or digest(path) != original['sha256']:
            raise ValueError('GPU 原始预测向量重复、长度不符或摘要变化')
        seen.add(path)
        sizes.append(size)
    if sizes[0] != sizes[1] or not 0 <= observed['token_id'] < sizes[0]:
        raise ValueError('GPU 接受 Token、logits 与概率的词表范围不同')
    return sizes[0]


def observed_rows(frame, prefix):
    positions = frame['positions']
    if not token_ids(positions) or not positions:
        raise ValueError('GPU worker 前向缺少有效输入位置')
    start = positions[0]
    if positions != list(range(start,len(prefix))):
        raise ValueError('GPU worker 输入位置与接受前缀不符')
    ids, logits = frame['input_ids'], frame['logits_indices']
    if not token_ids(ids) or not token_ids(logits) or ids != prefix[start:] or logits != [len(positions)-1]:
        raise ValueError('GPU worker 输入或全局有效预测行不属于已接受前缀')
    return positions


def accepted(root, step, index, token, seen):
    fields(step, ('forward_id','accepted','ranks'))
    event, _ = open_json(root,step['accepted'],seen)
    for key in ('trace_id','internal_id','forward_id'):
        if not isinstance(event.get(key),str) or not event[key].strip():
            raise ValueError('GPU 接受事件缺少 ' + key)
    expected = {'forward_id':step['forward_id'], 'output_index':index, 'token_id':token}
    if any(type(event.get(k)) is not type(v) or event[k] != v for k,v in expected.items()):
        raise ValueError('GPU 接受事件与逐步前向、位置或 Token 不符')
    return event


def member_frames(root, refs, members, seen, gaps):
    if not isinstance(refs, list) or not refs or len(refs) > len(members):
        raise ValueError('GPU 单步原始前向缺少输出 rank 或成员列表无效')
    for rank, device in enumerate(members):
        if rank >= len(refs) or refs[rank] is None:
            if rank == 0:
                raise ValueError('GPU 目标预测未绑定输出 rank')
            gaps.add(f'GPU 缺少 rank {rank} 的前向记录')
            continue
        try:
            frame, path = open_json(root, refs[rank], seen)
        except FileNotFoundError:
            if rank == 0:
                raise
            gaps.add(f'GPU 缺少 rank {rank} 的前向文件')
            continue
        yield rank, device, frame, path


def verify_step(record, root, step, event, prefix, members, seen, graph_outputs, gaps):
    refs = step['ranks']
    identity = {key:event[key] for key in ('trace_id','internal_id','forward_id','output_index')}
    positions, size = None, None
    for rank, device, frame, path in member_frames(root, refs, members, seen, gaps):
        expected = {**identity, 'rank':rank, 'device':device}
        if any(type(frame.get(k)) is not type(v) or frame[k] != v for k,v in expected.items()):
            raise ValueError('GPU 原始 worker 帧与调度请求、输出位置、rank 或物理设备不符')
        timeline.bind(graph_outputs,frame,event,rank,gaps)
        rows = observed_rows(frame,prefix)
        if positions is not None and positions != rows:
            raise ValueError('GPU 同次调度各 rank 的实际输入行不同')
        positions = rows
        if rank == 0:
            size = verify_output(record,event['output_index'],frame['prediction'],path.parent,root,seen)
        elif 'prediction' in frame:
            raise ValueError('GPU 非输出 rank 出现额外的全词表预测')
    return size


def verify(record, source):
    steps, tokens = record['native_forwards'], record['output_token_ids']
    if not token_ids(tokens) or not tokens or not isinstance(steps,list) or len(steps) != len(tokens):
        raise ValueError('GPU 每个接受 Token 需要唯一一组调度及 rank 原件')
    if not all(len(record[k]) == len(tokens) for k in ('raw_logits','processed_probs')):
        raise ValueError('GPU 两种导出向量的数量与实际接受步数不同')
    prefix = record['prompt_token_ids'][:]
    if not token_ids(prefix) or not prefix:
        raise ValueError('GPU 采集记录缺少实际 prompt')
    root = Path(source['path']).parent
    members = devices(record)
    seen, forwards, requests, vocab = set(), set(), set(), set()
    gaps = set()
    try:
        graph_outputs = timeline.physical(record, root, members, seen, open_json)
    except (FileNotFoundError, timeline.MissingTrace) as exc:
        gaps.add('GPU 图轨迹不完整：' + str(exc))
        graph_outputs = None
    for index,(step,token) in enumerate(zip(steps,tokens)):
        event = accepted(root,step,index,token,seen)
        requests.add((event['trace_id'],event['internal_id']))
        forwards.add(event['forward_id'])
        vocab.add(verify_step(record,root,step,event,prefix,members,seen,graph_outputs,gaps))
        prefix.append(token)
    if len(requests) != 1 or len(forwards) != len(tokens) or len(vocab) != 1:
        raise ValueError('GPU 逐步原件串题、前向重复或词表发生变化')
    trace_id, internal = requests.pop()
    batch_history.verify(record, root, members, (trace_id, internal), open_json)
    return trace_id, sorted(gaps)
