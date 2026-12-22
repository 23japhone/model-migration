"""正式 benchmark 请求的 begin/arm/seal/end；此入口不发送推理请求。"""
import os
from pathlib import Path
import re
import uuid

from ... import outputs, request as schema
from ...evidence import read_bound, safe_text, write_json
from .adapters.state import read
from .generation import tensor_alignment, token_prediction
from .batch_identity import session as batches
from .lease import identity, locked, no_lease, owned
from .service import deployment, live
from .tensors import file_ref


def validate(request):
    if request.get('profile') in ('batch_identity', 'batch_joint'):
        return batches.validate_arm(request, validate)
    schema.fields(request, ['operation', 'source'], ['owner_pid', 'sample_key', 'native_id', 'trace_id', 'http', 'cache_output_index', 'cache_capture', 'profile', 'tensor_plan', 'response_id'])
    schema.fields(request['source'], ['path', 'sha256']); schema.absolute(request['source']['path'])
    if not schema.HASH.fullmatch(str(request['source']['sha256'])): raise ValueError('来源摘要无效')
    op = request['operation']
    if op in ('graph-trace', 'batch-trace'):
        from .aclgraph.trace import validate_lookup
        return validate_lookup(request)
    if op == 'check':
        schema.fields(request, ['operation', 'source', 'profile'])
        if request['profile'] not in ('token_prediction', 'attention_replay'):
            raise ValueError('check 仅用于 token_prediction 或 attention_replay')
        return
    permitted = {'begin': {'owner_pid'}, 'arm': {'sample_key', 'native_id', 'trace_id'},
                 'seal': {'trace_id', 'http'}, 'end': set(), 'status': set()}
    profile = request.get('profile')
    if profile == 'tensor_alignment':
        tensor_alignment.validate_selection(request)
        permitted['arm'].update(('profile', 'tensor_plan'))
    elif 'profile' in request:
        token_prediction.validate_selection(request)
        permitted['arm'].add('profile')
    if 'cache_output_index' in request:
        validate_cache_selection(request)
        permitted['arm'].add('cache_output_index')
    if 'cache_capture' in request:
        validate_full_request(request)
        permitted['arm'].add('cache_capture')
    if op not in permitted or set(request) - {'operation', 'source'} != permitted[op]:
        raise ValueError('采集会话操作字段不一致')
    if op == 'begin' and (type(request['owner_pid']) is not int or request['owner_pid'] <= 0):
        raise ValueError('owner_pid 无效')
    validate_operation(request)


def validate_cache_selection(request):
    if request['operation'] != 'arm' or type(request['cache_output_index']) is not int or request['cache_output_index'] < 1:
        raise ValueError('cache_output_index 须为 arm 的正整数输出序号（decode）')


def validate_full_request(request):
    value = request['cache_capture']
    schema.fields(value, ['mode', 'max_request_snapshot_bytes'], ['prefix_reuse', 'observe_values'])
    if type(value.get('prefix_reuse', False)) is not bool:
        raise ValueError('prefix_reuse 须为布尔值')
    if 'observe_values' in value and (not value.get('prefix_reuse') or type(value['observe_values']) is not bool):
        raise ValueError('observe_values 仅用于跨请求前缀观测')
    budget = value['max_request_snapshot_bytes']
    if (request['operation'] != 'arm' or 'cache_output_index' in request or value['mode'] != 'full_request'
            or type(budget) is not int or budget <= 0):
        raise ValueError('全程采集需要独立的 arm 选择和正整数请求预算')


def valid_sample_key(request):
    value = request['sample_key']
    return (isinstance(value, str) and bool(value)) or (request.get('profile') in ('token_prediction','tensor_alignment') and type(value) is int)


def validate_operation(request):
    op = request['operation']
    if op in ('arm', 'seal') and not re.fullmatch(r'[a-zA-Z0-9_-]{1,96}', str(request['trace_id'])):
        raise ValueError('trace_id 无效')
    if op == 'arm' and (not valid_sample_key(request) or
                        not isinstance(request['native_id'], (str, int)) or isinstance(request['native_id'], bool)):
        raise ValueError('必须提供原生样本身份')
    if op == 'seal':
        schema.fields(request['http'], ['request', 'response'])
        for ref in request['http'].values():
            schema.fields(ref, ['path', 'sha256']); schema.absolute(ref['path'])
            if not schema.HASH.fullmatch(str(ref['sha256'])): raise ValueError('HTTP 原件摘要无效')


def configure(root, prep):
    if prep.get('graph'):
        return prep['config']
    native = {**read_bound(prep['config']), 'dump_path': str(Path(prep['dump']['runtime_path']) / 'native'), 'dump_enable': True}
    path = root / 'capture-config.json'
    if path.exists() and read(path) != native: raise ValueError('派生采集配置冲突')
    if not path.exists(): write_json(path, native)
    return file_ref(path, root)


def probe_directory(target, declared):
    outputs.check(target, outputs.protected_roots(declared))
    folder = target / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def check_prediction(request, target):
    try:
        declared, handoff, prep = deployment(request['source'])
        folder = probe_directory(target, declared)
        ready = live(handoff, prep, folder)
        evidence = token_prediction.check_scheduling(Path(prep['config']['path']).parent, ready, prep['expected_ranks'])
        if request['profile'] == 'attention_replay':
            from .diagnostic.attention_replay import require_worker
            evidence['attention_replay'] = require_worker(ready)
        return 0, {'status': 'completed', **evidence}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return 3, {'status': 'blocked', 'reason': safe_text(error)}


def begin(request, target, run_id):
    declared, handoff, prep = deployment(request['source'])
    root = Path(prep['config']['path']).parent
    with locked(root):
        no_lease(root)
        owner = identity(request['owner_pid'])
        if owner['pid'] not in (os.getpid(), os.getppid()): raise ValueError('控制进程不是调用方')
        folder = probe_directory(target, declared)
        ready = live(handoff, prep, folder)
        if ready.get('coverage_capability') not in ('modules_and_registered_apis', 'graph_replay', 'request_identity'):
            raise ValueError('旧 worker 缺少完整调用清单能力，请使用新适配器部署')
        authority = {'schema_version': '1.0', 'source': request['source'], 'root': str(root), 'owner': owner,
                     'nonce': uuid.uuid4().hex, 'run_id': run_id, 'derived_config': configure(root, prep)}
        if 'observed_hooks' in ready:
            authority['observed_hooks'] = ready['observed_hooks']
            authority['capture_protocol'] = ready['capture_protocol']
        path = folder / 'capture-session.json'; write_json(path, authority); reference = file_ref(path, folder)
        write_json(root / 'lease.json', {'session': reference, 'nonce': authority['nonce'], 'state': 'idle', 'sealed': []})
        return 0, {'status': 'completed', 'session': reference}


def verify_arm(request, root, ready, preparation):
    if request.get('profile') == 'tensor_alignment':
        return tensor_alignment.verify_worker(ready)
    if 'profile' in request:
        return token_prediction.check_scheduling(root, ready, preparation['expected_ranks'])
    from .adapters.eager_calls import require_module_hooks
    require_module_hooks(ready)
    if request.get('cache_capture', {}).get('prefix_reuse') and not ready.get('decode_cache', {}).get('prefix_reuse'):
        raise ValueError('实际 worker 缺少单卡 Eager 本地前缀缓存能力')
    if ready.get('mode') == 'aclgraph':
        from .aclgraph.config import check_collection
        check_collection(request, ready)
    if 'cache_capture' in request and not ready.get('decode_cache', {}).get('full_request'):
        raise ValueError('实际 worker 缺少全层 full_request 能力')
    if 'cache_output_index' in request or 'cache_capture' in request:
        from .cache_evidence import check_ready
        for worker in ready.get('rank_workers', [ready]):
            check_ready(root, worker, preparation)
    if 'rank_workers' in ready and 'cache_output_index' in request:
        raise ValueError('多卡 TP 缓存采集要求 full_request')


def arm(request, root, lease, ready, preparation):
    allowed = ('token_prediction', 'tensor_alignment') if ready.get('continuous_batching') else ('token_prediction',)
    if ready.get('synchronous') is False and request.get('profile') not in allowed:
        raise ValueError('异步 worker 仅支持批次身份和联合采集')
    if lease['state'] != 'idle' or (root / 'active.json').exists(): raise ValueError('已有活动请求')
    if any(row['trace_id'] == request['trace_id'] for row in lease['sealed']): raise ValueError('trace_id 已使用')
    verify_arm(request, root, ready, preparation)
    folder = root / ('request-' + uuid.uuid4().hex); folder.mkdir(mode=0o700)
    if request.get('profile') == 'tensor_alignment':
        tensor_alignment.snapshot_plan(request, folder, ready)
    write_json(folder / 'intent.json', {**request, 'request_id': request['trace_id'], 'session_mode': True})
    if 'rank_workers' in ready:
        from .parallel.topology import bind_at_arm
        from .aclgraph.receipt import engine_binding
        lease['members'] = bind_at_arm(folder, ready)
        lease.update(engine_binding(ready))
    if ready.get('mode') == 'aclgraph' and 'rank_workers' not in ready:
        from .aclgraph.receipt import bind_worker
        lease['graph_worker'] = bind_worker(folder, ready)
    lease.update(state='armed', directory=folder.name, trace_id=request['trace_id'])
    write_json(root / 'lease.json', lease)
    write_json(root / 'active.json', {'directory': folder.name})
    return {'status': 'completed', 'directory': folder.name, 'trace_id': request['trace_id']}


def operation_worker(operation, root, lease, handoff, prep, attempt):
    def inspect():
        return live(handoff, prep, attempt)

    if operation != 'seal':
        return inspect()
    if 'graph_worker' in lease:
        from .aclgraph.receipt import seal_worker
        return seal_worker(lease['graph_worker'], inspect)
    if 'members' in lease:
        from .parallel.topology import group_size, seal_members
        size = group_size(read_bound(prep['parallel']))
        from .aclgraph.receipt import check_engine
        return check_engine(lease, seal_members(root / lease['directory'], lease['members'], inspect, size=size))
    if 'group_id' in lease and batches.confirmed(root / lease['group_id']):
        return None
    return inspect()


def operate(request, target):
    authority = read_bound(request['source']); root = Path(authority['root'])
    with locked(root):
        lease = owned(root, authority, request['source'])
        declared, handoff, prep = deployment(authority['source'])
        read_bound(authority['derived_config'])
        if request['operation'] == 'end':
            if 'group_id' in lease:
                batches.close_group(root, lease)
            elif lease['state'] == 'armed':
                folder = root / lease['directory']
                if (folder/'request.json').exists() and not (folder/'frontend-end.json').exists():
                    raise ValueError('实际请求尚未结束，保留活动租约；不能让后续采集混入该前向')
                write_json(folder / 'aborted.json', {'reason': '会话结束时请求未完整封存', 'trace_id': lease['trace_id']})
                (root / 'active.json').unlink(missing_ok=True)
            write_json(Path(request['source']['path']).parent / 'session-end.json', lease)
            (root / 'lease.json').unlink()
            return {'status': 'completed', 'sealed': lease['sealed'], 'previous_state': lease['state']}
        attempt = probe_directory(target, declared)
        ready = operation_worker(request['operation'], root, lease, handoff, prep, attempt)
        if ready is not None and 'observed_hooks' in authority and ready.get('observed_hooks') != authority['observed_hooks']:
            if ready.get('service_errors'):
                raise ValueError('; '.join(ready['service_errors']))
            raise ValueError('会话期间实际加载的采集挂点发生变化')
        if request.get('profile') in ('batch_identity', 'batch_joint'):
            return batches.arm(request, root, lease, ready, prep)
        if request['operation'] == 'seal' and 'group_id' in lease:
            return batches.finish_member(root, lease, request, authority, handoff)
        if request['operation'] == 'arm': return arm(request, root, lease, ready, prep)
        if request['operation'] == 'seal':
            from .session_receipt import seal
            result = seal(request, authority, handoff, root, lease, ready)
            lease.pop('members', None)
            lease.pop('graph_worker', None)
            lease.pop('graph_engine', None)
            lease['sealed'].append(result); lease.update(state='idle')
            write_json(root / 'lease.json', lease)
            (root / 'active.json').unlink()
            return result
        return {'status': 'completed', 'state': lease['state'], 'sealed': lease['sealed']}


def run(request, target, run_id):
    validate(request)
    if request['operation'] == 'batch-trace':
        from .batch_identity.workload_receipt import lookup
        return lookup(request, target)
    if request['operation'] == 'graph-trace':
        from .aclgraph.trace import lookup
        return lookup(request, target)
    if request['operation'] == 'check':
        return check_prediction(request, target)
    if request['operation'] == 'begin': return begin(request, target, run_id)
    result = operate(request, target)
    return int(result['status'] in ('incomplete', 'failed')), result
