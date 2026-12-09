"""从评测 HTTP 记录里提取异常检测所需的 (请求, 响应) 样本。

数据来源是评测期间的回环记录（http-capture/）：request.bin 存完整原始请求，
response.bin 存原始响应；图模式按回执绑定样本，其余任务沿用顺序。
"""

from collections import Counter
from pathlib import Path

from .anomaly_detect import collect_anomalies, load_profiles, output_evidence
from .evidence import load as _load_json, sha256
from .http_evidence import one_choice, prediction, raw_files


def response_view(body):
    """把原始响应归一化为 {content, tool_calls, reasoning_content}。

    chat 响应取 choices[0].message；completions 响应取 choices[0].text（无 tools/reasoning）。
    """
    choices = body.get('choices')
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get('message')
    if isinstance(message, dict):
        return {'content': message.get('content'),
                'tool_calls': message.get('tool_calls'),
                'reasoning_content': message.get('reasoning_content') or message.get('reasoning')}
    return {'content': choice.get('text'), 'tool_calls': None, 'reasoning_content': None}


def samples(task, files, graph_rows):
    """按已固定的原生样本归属关联 HTTP 响应，不依赖请求完成顺序。"""
    root = Path(task['output_root'])
    folder = root / 'http-capture'
    index_path = folder / 'index.json'
    _require_file(index_path, files)
    index = _load_json(index_path)
    records = index['requests']
    sample_ids = task['sample_ids']
    if index.get('errors') or len(records) != len(sample_ids):
        raise ValueError('HTTP 记录与已绑定题号数量不一致')
    owners, record_key = _prediction_owners(task, files, root)
    result = []
    used = set()
    for position, record in enumerate(records):
        if record.get('status') != 200 or record.get('errors'):
            continue
        request, response, view = _captured_response(folder, record, files)
        sample_id = owners.get(record_key(request, response))
        if not _matches_sample(sample_id, sample_ids, graph_rows, position, response.get('id')) or sample_id in used:
            continue
        used.add(sample_id)
        result.append((sample_id, request, view))
    order = {sample: index for index, sample in enumerate(sample_ids)}
    return sorted(result, key=lambda item: order[item[0]])


def _captured_response(folder, record, verified_files):
    files = {}
    request, response = raw_files(folder, record, files)
    if not isinstance(request, dict) or not request or not isinstance(response, dict):
        raise ValueError('原始 HTTP 请求或响应格式无效')
    choice = one_choice(response)
    view = response_view(response)
    view['finish_reason'] = choice.get('finish_reason')
    _check_files(folder.parent, files, verified_files)
    view['response_source'] = _capture_source(folder, record, 'response.bin')
    view['request_source'] = _capture_source(folder, record, 'request.bin')
    return request, response, view


def _matches_sample(sample_id, sample_ids, graph_rows, position, response_id):
    if sample_id not in sample_ids:
        return False
    if graph_rows is None:
        return True
    row = graph_rows.get(position, {})
    return (response_id and row.get('response_id') == response_id and row.get('sample_id') == sample_id
            and not row.get('identity_error'))


def _require_file(path, verified_files):
    if path.resolve() != path or verified_files.get(str(path)) != sha256(path):
        raise ValueError('HTTP 索引或原生预测未绑定原始评测摘要')


def _unique_owners(indexed):
    counts = Counter(key for key, _ in indexed)
    return {key: sample for key, sample in indexed if counts[key] == 1}


def _evalscope_owners(task, files, root):
    from .runtime.evalscope import results
    from .runtime.evalscope.binding import capture_rows
    from .runtime.evalscope.completion import http_record

    path, _ = results.result_paths(results.native_root(root), task)
    _require_file(path, files)
    errors = []
    predicted = results.records(path, 'predictions', task, errors)
    if errors:
        raise ValueError(errors[0])
    projected = capture_rows(predicted)
    owners = _unique_owners([((row['model_output'].get('id'), item['prediction']), row['id'])
                             for row, item in zip(predicted, projected)])

    def record_key(request, response):
        return response.get('id'), http_record(request, response)

    return owners, record_key


def _aisbench_key(request, response):
    return prediction(response)


def _prediction_owners(task, files, root):
    if task.get('backend') == 'evalscope':
        return _evalscope_owners(task, files, root)
    from .results import native_root, prediction_path, predictions

    path = prediction_path(native_root(root), task)
    _require_file(path, files)
    predicted, errors = predictions(path)
    if errors:
        raise ValueError(errors[0])
    return _unique_owners([(row['prediction'], row['id']) for row in predicted]), _aisbench_key


def _check_files(root, files, verified_files):
    if any(verified_files.get(str(root / name)) != digest for name, digest in files.items()):
        raise ValueError('HTTP 原始请求或响应未绑定原始评测摘要')


def _capture_source(folder, record, basename):
    relative, digest = next((name, digest) for name, digest in record['files'].items()
                            if Path(name).name == basename)
    return {'path': str(folder / relative), 'sha256': digest}


def _profiles_path():
    """解析 verify-agent-plus/references/anomaly-profiles.json 的绝对路径。"""
    return Path(__file__).resolve().parents[2] / 'references' / 'anomaly-profiles.json'


def _graph_rows(task):
    if 'graph_scope' not in task:
        return None
    from .runtime.evalscope.graph import history
    rows = history(task)['graph_execution'].get('requests', [])
    return {row['attempt']: row for row in rows}


def _task_observations(task, files):
    if not task.get('capture_required'):
        return [], '未采集 HTTP 证据'
    try:
        triples = samples(task, files, _graph_rows(task))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [], str(error)
    gap = None if len(triples) == len(task['sample_ids']) else '部分响应无法绑定原始题号'
    return triples, gap


def _review(triples):
    result = []
    for sample_id, request, response in triples:
        evidence = output_evidence(request, response)
        response['output_anomaly'] = evidence
        weak = [signal for signal in evidence['signals'] if signal['confidence'] == 'review']
        if weak or evidence['limited_fields']:
            result.append({'sample_id': sample_id, 'response': response['response_source'],
                           'finish_reason': response['finish_reason'],
                           'signals': weak, 'limited_fields': evidence['limited_fields']})
    return result


def from_evaluation(tasks, handoff, files):
    """从固定 HTTP 证据预筛，逐任务保留检查覆盖和需要复核的特征。"""
    profiles = load_profiles(_profiles_path())
    review = {'version': 1, 'tasks': []}
    result = []
    for task in tasks:
        service = {'endpoint': handoff['endpoint'], 'model': handoff['model']['name']}
        if 'graph_scope' in task:
            service['deployment'] = task['graph_scope']['deployment']
        triples, gap = _task_observations(task, files)
        review['tasks'].append({'dataset': task['dataset'], 'checked': len(triples),
                                'expected': len(task['sample_ids']), 'gap': gap, 'review': _review(triples)})
        result.extend(collect_anomalies(profiles, triples, service))
    return result, review


def from_history(source, details):
    """按原始部署证据绑定历史复筛，当前服务不参与。"""
    from .inputs import deployment
    try:
        _, _, handoff = deployment(source['inputs']['deployment'], details.get('hardware') == 'gpu')
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [], {'version': 1, 'gap': str(error), 'tasks': []}
    return from_evaluation(details['tasks'], handoff, details['files'])


def screen_history(source, details, values, manifest):
    if source['operation'] == 'run' and source['status'] == 'completed' and all(row['valid'] for row in values):
        manifest['anomalies'], manifest['detailed_report']['anomaly_screen'] = from_history(source, details)
