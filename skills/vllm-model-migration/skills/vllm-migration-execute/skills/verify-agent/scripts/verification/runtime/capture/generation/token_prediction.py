"""同步 Eager 的纯文本贪心预测。归一化概率来自实际选词前分数。"""
import math
from pathlib import Path

from ....evidence import write_json
from ..adapters.state import read
from ..index import correlate, vector
from ..tensors import file_ref


def validate_selection(request):
    if (request.get('profile') != 'token_prediction' or request['operation'] != 'arm'
            or 'cache_output_index' in request or 'cache_capture' in request):
        raise ValueError('token_prediction 须在 arm 单独选择，不支持缓存快照')


def verify_worker(ready):
    if 'rank_workers' in ready:
        from ..parallel.precision import verify_workers
        return verify_workers(ready, 'token_prediction')
    if (ready.get('token_prediction') is not True or ready.get('mode') not in ('eager', 'aclgraph')
            or (ready.get('synchronous') is False and not ready.get('continuous_batching'))):
        raise ValueError('需要支持 token_prediction 的单卡同步 Eager worker')


def check_scheduling(root, ready, expected_ranks):
    path = root / 'engine-scheduling.json'
    if not path.is_file():
        raise ValueError('引擎缺少实际调度回执，无法确认同步')
    engine = read(path)
    if not isinstance(engine, dict):
        raise ValueError('引擎调度回执格式无效')
    identity = ready.get('engine_identity', {})
    for field in ('pid', 'namespace', 'start_ticks', 'adapter_files', 'capture_protocol'):
        if field not in identity or engine.get(field) != identity[field]:
            raise ValueError('引擎调度回执与已核验的引擎身份不符：' + field)
    expected_async = ready.get('continuous_batching', {}).get('scheduling_mode') == 'async'
    observed = scheduling_value(engine, 'async_scheduling', '引擎', expected_async)
    members = ready.get('rank_workers', [ready])
    ranks = [member.get('rank') for member in members]
    if ranks != list(range(expected_ranks)):
        raise ValueError(f'部署预期 rank 0 至 {expected_ranks - 1}，实际采集成员为 {ranks}')
    workers = []
    for member in members:
        rank = member['rank']
        if member.get('continuous_batching') != ready.get('continuous_batching'):
            raise ValueError(f'rank {rank} 的批处理配置与输出 rank 不同')
        actual = scheduling_value(member, 'use_async_scheduling', f'rank {rank}', expected_async)
        workers.append({'rank': rank, 'pid': member['pid'], 'use_async_scheduling': actual})
    verify_worker(ready)
    return {'engine': {'pid': engine['pid'], 'async_scheduling': observed}, 'workers': workers}


def scheduling_value(record, field, role, expected=False):
    actual = record.get(field, '缺失')
    if actual is not expected:
        raise ValueError(f'{role} 要求 {field}={expected}，实际为 {actual!r}')
    return actual


def portable_vector(folder, frame, name, vocab_size, protocol=1):
    if protocol == 2:
        from ..adapters.alignment.vector_origin import verify
        verify(folder, frame, name)
    meta = frame[name]
    if meta['size'] != vocab_size or Path(meta['file']).name != meta['file']:
        raise ValueError('预测向量词表长度或文件名不符')
    disk_ref = file_ref(folder / meta['file'], folder)
    if protocol == 2 and disk_ref['sha256'] != meta['sha256']:
        raise ValueError(f'{name} 向量与生产时的摘要不同')
    values = vector({**meta, **disk_ref})
    return {'path': meta['file'], 'sha256': disk_ref['sha256'],
            'dtype': meta['dtype'].removeprefix('torch.'), 'size': vocab_size}, values


def prediction(folder, mapped, tokens, index, ready, *, request_folder=None):
    frame = read(folder / f'prediction-{index}.json')
    accepted = read((request_folder or folder) / f'accepted-{index}.json')
    identity = ('forward_id', 'output_index', 'internal_id')
    if (frame.get('profile') != 'token_prediction' or frame['output_index'] != index
            or frame['internal_id'] != mapped['internal_id'] or any(frame[k] != accepted[k] for k in identity)):
        raise ValueError(f'第 {index} 步的 worker 与实际接受事件身份不符')
    verify_forward(folder, ready, frame, mapped)
    correlate(mapped['prompt_ids'], tokens, index, frame, frame['candidate'], accepted['token_id'])
    raw, _ = portable_vector(folder, frame, 'raw', ready['vocab_size'], ready.get('capture_protocol', 1))
    probs, values = portable_vector(folder, frame, 'processed_probs', ready['vocab_size'], ready.get('capture_protocol', 1))
    if not all(0 <= p <= 1 for p in values) or not math.isclose(math.fsum(values), 1., rel_tol=1e-6):
        raise ValueError('处理后的概率不是有效的全词表分布')
    if not 0 <= tokens[index] < len(values) or values[tokens[index]] != max(values):
        raise ValueError('实际接受 Token 与贪心分布不符')
    return raw, probs


def verify_forward(folder, ready, frame, mapped):
    from ..adapters.batch.workload_trace import member_metadata
    row = member_metadata(frame)['batch_row'] if ready.get('continuous_batching') else 0
    if ready.get('capture_protocol') == 2 and (frame['batch_row'] != row or frame['rank'] != ready.get('output_rank', 0)):
        raise ValueError('预测向量的生产 rank 或请求行与部署不同')
    if frame != read(folder / (frame['forward_id'] + '.json')):
        raise ValueError('采样行与原始前向不同')
    end = read(folder / ('end-' + frame['forward_id'] + '.json'))
    if end['internal_id'] != mapped['internal_id'] or end['forward_id'] != frame['forward_id'] or end.get('status') != 'completed':
        raise ValueError('前向回执身份有误')


def bound_generation(folder, request):
    from ..session_receipt import http_json, mapped_response
    payload = http_json(request['http']['request'])
    observed = read(folder / 'frontend-payload-digest.json')
    if observed['http_sha256'] != request['http']['request']['sha256']:
        raise ValueError('提交的 HTTP 原件与真实前端接收的请求不同')
    if (payload.get('stream') or payload.get('n', 1) != 1 or payload.get('temperature') != 0
            or payload.get('return_token_ids') is not True):
        raise ValueError('Token 采集需要显式贪心、单输出、非流式和 return_token_ids=true')
    mapped, engine, response = mapped_response(folder, request)
    if mapped.get('mm_features') or not engine.get('finished') or not engine['finish_reason']:
        raise ValueError('需要已结束的纯文本请求')
    choice, = response['choices']
    if (choice.get('token_ids') != engine['token_ids'] or choice['finish_reason'] != engine['finish_reason']
            or read(folder / 'frontend-end.json')['trace_id'] != request['trace_id']):
        raise ValueError('HTTP 返回、引擎实际接受的 Token、停止原因或 trace 不符')
    return mapped, engine, choice.get('stop_reason')


def termination(reason, trigger):
    if reason != 'stop':
        return reason
    if type(trigger) is int:
        return 'stop_token:' + str(trigger)
    if isinstance(trigger, str) and trigger:
        return 'stop_string:' + trigger
    return 'unknown_stop'


def capture_predictions(folder, intent, ready, mapped, tokens):
    from ..parallel import precision
    from ..session_receipt import completed_forwards
    directory, extra = folder, {}
    if 'rank_workers' in ready:
        from ..parallel.inventory import capture
        entries = precision.timeline(folder, intent, ready, mapped, tokens)
        extra.update(capture(folder, entries, ready))
        directory = folder / f"rank{ready['output_rank']}"
        extra['topology'] = precision.topology(ready)
    else:
        completed_forwards(folder)
    rows = [prediction(directory, mapped, tokens, i, ready, request_folder=folder) for i in range(len(tokens))]
    if extra:
        precision.verify_vector_files(folder, directory, [v for row in rows for v in row])
        rows = [[precision.qualify_prediction(v, directory) for v in row] for row in rows]
    return [r[0] for r in rows], [r[1] for r in rows], extra


def seal(request, authority, handoff, folder, intent, ready):
    verify_worker(ready)
    if ready.get('service_errors'):
        raise ValueError('；'.join(ready['service_errors']))
    errors = list(folder.glob('error-*.json'))
    if errors:
        raise ValueError(read(errors[0])['error'])
    mapped, engine, stop_trigger = bound_generation(folder, request)
    tokens = engine['token_ids']
    raw, probs, extra = capture_predictions(folder, intent, ready, mapped, tokens)
    if 'rank_workers' not in ready and tokens:
        from ..parallel.inventory import single
        extra.update(single(folder, handoff))
    if ready.get('mode') == 'aclgraph':
        from ..aclgraph.trace import seal_trace
        extra['graph_trace'] = seal_trace(folder, ready, tokens)
        if 'rank_workers' not in ready and 'physical_id' in ready:
            extra['topology'] = {'tp_size':1, 'devices':[str(ready['physical_id'])]}
    if len(list(folder.glob('accepted-*.json'))) != len(tokens):
        raise ValueError('调度器接受数量与最终响应不符')
    sample_path = folder / 'token-sample.json'
    write_json(sample_path, {'sample_id': intent['sample_key'],
                            'prompt_token_ids': mapped['prompt_ids'], 'output_token_ids': tokens,
                            'stop_reason': termination(engine['finish_reason'], stop_trigger),
                            'raw_logits': raw, 'processed_probs': probs, **extra})
    sample = file_ref(sample_path, folder)
    path = folder / 'capture-receipt.json'
    receipt = {'profile': 'token_prediction', 'trace_id': request['trace_id'], 'sample_key': intent['sample_key'],
               **extra, 'native_id': intent['native_id'], 'source': authority['source'], 'http': request['http'],
               'preparation': handoff['worker_capture']['receipt'], 'token_sample': sample,
               'finish_reason': engine['finish_reason'], 'stop_trigger': stop_trigger,
               'engine_input': file_ref(folder / 'request.json', folder),
               'engine_output': file_ref(folder / 'engine-output.json', folder)}
    write_json(path, receipt)
    return {'status': 'completed', 'trace_id': request['trace_id'], 'sample_key': intent['sample_key'],
            'native_id': intent['native_id'], 'token_count': len(tokens), 'token_sample': sample,
            'receipt': file_ref(path, folder)}
