"""在客户 GPU 引擎上按容量接纳请求，按引擎接受事件封存每个成员。"""
import os
from pathlib import Path
from uuid import uuid4

from ..record import write_json
from .package import read, ref, seal_token
from .request import sampling


def scheduler_options(batch):
    if not isinstance(batch, dict) or set(batch) - {'max_in_flight', 'scheduling_mode', 'companions'}:
        raise ValueError('GPU continuous_batching 需要有效的调度配置')
    mode, limit = batch.get('scheduling_mode', 'sync'), batch.get('max_in_flight', 2)
    if mode not in ('sync', 'async') or type(limit) is not int or limit < 2:
        raise ValueError('GPU 的调度模式或并发度无效')
    cls = 'AsyncBatchScheduler' if mode == 'async' else 'SyncBatchScheduler'
    return {'max_num_seqs': limit, 'async_scheduling': mode == 'async',
            'scheduler_cls': 'verification.gpu_capture.offline.batch_scheduler.' + cls}


def companions(policy):
    rows = policy.get('companions', [])
    if not isinstance(rows, list):
        raise ValueError('GPU 陪跑请求须为列表')
    for row in rows:
        if not isinstance(row, dict) or set(row) - {'prompt_token_ids', 'generation_config'}:
            raise ValueError('GPU 陪跑请求含未知字段')
        tokens = row.get('prompt_token_ids')
        if not isinstance(tokens, list) or not tokens or any(type(i) is not int or i < 0 for i in tokens):
            raise ValueError('GPU 陪跑请求需要真实的非负 prompt Token ID')
    return rows


def drive(engine, members, limit):
    from vllm import SamplingParams
    queue = iter(members.items())
    active, finished = set(), {}
    while len(finished) < len(members):
        while len(active) < limit:
            pair = next(queue, None)
            if pair is None:
                break
            key, member = pair
            engine.add_request(key, {'prompt_token_ids': member['prompt_token_ids']},
                               SamplingParams.from_optional(**member['params']), trace_headers={'precision-member': key})
            active.add(key)
        for item in engine.step():
            if item.finished:
                active.remove(item.request_id)
                finished[item.request_id] = item
    return finished


def observe_submission(executor, packet, future, root):
    fid = next(iter(packet.values()))['forward_id']
    pending = {key: item for key, item in getattr(executor, '_collection_futures', {}).items() if not item.done()}
    evidence = {'forward_id':fid, 'previous_pending':list(pending), 'executor_pid':os.getpid()}
    if callable(getattr(future, 'done', None)):
        pending[fid] = future
    executor._collection_futures = pending
    for step in packet.values():
        folder = root / step['trace_id']
        write_json(folder / ('submit-' + fid + '.json'), evidence)


def store_frame(path, frame):
    if path.is_file():
        if read(path) != frame:
            raise ValueError('已封存的 GPU 成员前向与本次原件不符')
    else:
        write_json(path, frame)


def materialize(folder, options, tokens):
    from .package import acceptance
    for event in acceptance(folder, options, tokens):
        layout = None
        for rank in range(len(options['devices'])):
            directory = folder / f'rank-{rank}'
            fid = event['forward_id']
            frame = read(directory / ('forward-' + fid + '.json'))
            if frame['trace_id'] != options['trace_id'] or frame['output_index'] != event['output_index']:
                raise ValueError('GPU 批次中的有效输出位置与接受记录不同')
            actual = {key:frame[key] for key in ('batch_members','batch_row','token_range','packed_logits_index','batch_num_tokens')}
            if layout is not None and layout != actual:
                raise ValueError('GPU 各 rank 的实际批次成员、有效行或采样位置不同')
            layout = actual
            members = frame['batch_members']
            if len(set(members)) != len(members) or members[frame['batch_row']] != frame['trace_id']:
                raise ValueError('GPU 前向的采样行属于其他请求')
            if rank == 0:
                frame['prediction'] = read(directory / ('candidate-' + fid + '.json'))
            store_frame(directory / f"frame-{event['output_index']}.json", frame)
    from .batch_frames import history
    return history(folder, options)


def submissions(folder):
    paths = sorted(folder.glob('submit-*.json'))
    return {'async_overlap': any(read(path)['previous_pending'] for path in paths),
            'submissions': [ref(path, folder) for path in paths]}


def seal(folder, options, reply, actual):
    from .package import verified_reply
    tokens, _ = verified_reply(options, reply)
    history = materialize(folder, options, tokens)
    result = {**seal_token(folder, options, reply), **history, **submissions(folder), 'gpu_engine': actual['gpu_engine'],
              'scheduling_mode': options['continuous_batching']['scheduling_mode']}
    path = folder / 'token-record.json'
    write_json(path, result)
    review = {**options['case'], 'hardware': 'gpu', 'record_sha256': ref(path, folder)['sha256'],
              'quality_report_sha256': options['quality_report_sha256'], 'status': 'unavailable',
              'reason': '本次独立重放未运行原生数据集评分器'}
    write_json(folder / 'review.json', review)
    return {**options['case'], 'record': ref(path, folder.parent), 'review': ref(folder / 'review.json', folder.parent)}


def collect_group(llm, root, source, request, devices, uuids, files, rows, mode, policy):
    peers = companions(policy)
    if request['format'] != 'gpu-token-collection-request-v1' or len(rows) + len(peers) < 2:
        raise ValueError('GPU 混批预测需要至少两个冻结请求')
    limits = scheduler_options(policy)
    policy = {'max_in_flight': limits['max_num_seqs'], 'scheduling_mode': 'async' if limits['async_scheduling'] else 'sync'}
    options = {'devices': devices, 'uuids': [u.lower().removeprefix('gpu-') for u in uuids], 'model_files': files,
               'model_identity': request['model_identity'], 'graph_mode': mode, 'continuous_batching': policy,
               'quality_report_sha256': request['quality_report_sha256'], 'folder': str(root), 'inventory': False}
    members = prepare_members(root, options, rows, peers, request.get('generation_config', {}))
    return run_members(llm, root, source, request, devices, options, members, limits)


def prepare_members(root, options, rows, peers, generation):
    members = {}
    for index, row in enumerate([*rows, *peers]):
        scored = index < len(rows)
        key = uuid4().hex
        case = {k: row[k] for k in ('sample_id', 'subset')} if scored else None
        members[key] = {**options, 'case': case, 'trace_id': key,
                        'prompt_token_ids': row['prompt_token_ids'],
                        'params': sampling(row.get('generation_config', generation))}
        for rank in range(len(options['devices'])):
            (root / key / f'rank-{rank}').mkdir(parents=True)
    write_json(root / 'batch-requests.json', {key: {k: opt[k] for k in ('case', 'prompt_token_ids', 'params')} for key, opt in members.items()})
    return members


def run_members(llm, root, source, request, devices, options, members, limits):
    from .driver import rank_set
    active = root / 'active.json'
    write_json(active, {'trace_id': uuid4().hex, 'members': list(members)})
    try:
        actual = rank_set(llm.collective_rpc('gpu_capture_arm', args=(options,)), devices)
        replies = drive(llm.llm_engine, members, limits['max_num_seqs'])
        if sorted(llm.collective_rpc('gpu_capture_disarm')) != list(range(len(devices))):
            raise ValueError('GPU 混批采集结束时缺少实际 rank')
    except Exception:
        llm.collective_rpc('gpu_capture_cancel')
        raise
    finally:
        active.unlink(missing_ok=True)
    entries, errors = [], []
    for key, opts in members.items():
        if opts['case'] is None:
            continue
        try:
            entries.append(seal(root / key, opts, replies[key], actual))
        except (OSError, KeyError, ValueError, TypeError) as error:
            errors.append({**opts['case'], 'reason': str(error)})
    if errors:
        write_json(root / 'collection-errors.json', errors)
    path = root / 'token-bundle.json'
    write_json(path, {'format': 'token-prediction-bundle-v1', 'hardware': 'gpu', 'source': ref(source, root),
                      'quality_report_sha256': request['quality_report_sha256'], 'cases': entries})
    return path, not errors
