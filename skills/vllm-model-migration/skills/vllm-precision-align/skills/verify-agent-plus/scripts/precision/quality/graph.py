"""联合子集质量测量复用普通评测的 HTTP 记录和图回查。"""
from urllib.parse import urlsplit

from ..evidence import load, sha256, write
from ..runtime.capture import recording
from ..runtime.evalscope import graph
from ..runtime.evalscope.completion import validate_response
from ..runtime.evalscope.results import records
from coordination.runtime import graph_trace, sources


def run(measurement, attempt, tasks, native):
    if not tasks or not {'graph_scope', 'batch_scope'}.intersection(tasks[0]):
        return native(measurement, attempt)
    root = attempt / 'scope'
    root.mkdir(exist_ok=True)
    timeout = measurement['evaluator'].get('timeout_seconds', 14400)
    with recording(tasks[0]['endpoint'], root / 'http-capture', min(timeout, 3600), validate_response) as endpoint:
        value = load(attempt / 'effective-config.json')
        path = attempt / 'graph-proxy-config.json'
        write(path, {**value, 'api_url': endpoint + '/v1'})
        return native(measurement, attempt, path)


def execution_files(root, tasks):
    if not tasks or not {'graph_scope', 'batch_scope'}.intersection(tasks[0]):
        return {}
    paths = (root/'graph-proxy-config.json', root/'scope/http-capture/index.json')
    return {str(path): sha256(path) for path in paths}


def execution_suffix(root, files, config, tasks):
    proof = execution_files(root, tasks)
    if not proof:
        return ['run', str(root/'effective-config.json')]
    if any(files.get(path) != digest for path, digest in proof.items()):
        raise ValueError('图模式质量测量缺少原始代理配置或 HTTP 索引的摘要绑定')
    capture = load(root/'scope/http-capture/index.json')
    proxy = capture['proxy_url']
    upstream = capture['upstream_url']
    if (proxy != 'http://127.0.0.1:' + str(urlsplit(proxy).port)
            or config['api_url'].rstrip('/') != upstream.rstrip('/') + '/v1'
            or any(task['endpoint'] != upstream for task in tasks)):
        raise ValueError('图模式 HTTP 记录器与原始服务或回环代理不一致')
    path = root/'graph-proxy-config.json'
    if load(path) != {**config, 'api_url': proxy + '/v1'}:
        raise ValueError('图模式执行配置与原始配置、代理地址不一致')
    return ['run', str(path), 'graph']


def ledger(root, tasks):
    predicted = []
    for task in tasks:
        stem = task['benchmark'] + '_' + task['subset'] + '.jsonl'
        path = root / 'evalscope/predictions' / task['model_abbr'] / stem
        predicted.extend({**row, 'subset': task['subset']} for row in records(path, 'predictions', task, []))
    joint = {'subset': None, 'output_root': str(root), 'sample_ids': {i for t in tasks for i in t['sample_ids']}}
    return graph.attempts(joint, predicted)


def archive(attempt, tasks, details):
    if tasks and 'batch_scope' in tasks[0]:
        from ..runtime.evalscope.workload import archive_rows
        root = attempt / 'scope'
        reference = archive_rows(root, tasks[0]['batch_scope'], ledger(root, tasks), load(root/'http-capture/index.json')['requests'])
        details['batch_reports'] = {t['subset']: reference for t in tasks}
    if not tasks or 'graph_scope' not in tasks[0]:
        return historical(details)
    scope = tasks[0]['graph_scope']
    root = attempt / 'scope'
    try:
        outcome = graph_trace.summarize(ledger(root, tasks), lambda key: graph_trace.read(scope, key, root/'graph-replays'))
    except (KeyError, ValueError, TypeError, OSError) as error:
        outcome = {'reason': str(error), 'requests': []}
    details['graph_reports'] = {}
    for task in tasks:
        subset = task['subset']
        rows = [row for row in outcome['requests'] if row.get('subset') == subset]
        result = {**outcome, 'scope': scope, 'requests': rows, 'counts': graph_trace.count_statuses(rows),
                  **graph.sample_coverage(task, rows)}
        path = root / ('graph-evidence-' + subset + '.json')
        write(path, result)
        details['graph_reports'][subset] = sources.ref(path)
    known = set(details['graph_reports'])
    details['unattributed_graph_attempts'] = [r for r in outcome['requests'] if r.get('subset') not in known]
    return historical(details)


def historical(details):
    batch = {'continuous_batching': details['batch_reports']} if 'batch_reports' in details else {}
    if 'graph_reports' not in details:
        return batch
    results = {}
    for task in details['tasks']:
        ref = details['graph_reports'].get(task['subset'])
        results[task['subset']] = graph.history({**task, 'graph_report': ref})['graph_execution']
    return {**batch, 'graph_execution': {'subsets': results, 'unattributed_requests': details['unattributed_graph_attempts']}}
