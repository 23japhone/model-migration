"""联合子集质量测量复用普通评测的 HTTP 记录和图回查。"""
from ..evidence import load, write
from ..runtime.capture import recording
from ..runtime.evalscope import graph
from ..runtime.evalscope.completion import validate_response
from ..runtime.evalscope.results import records
from coordination.runtime import graph_trace, sources


def run(measurement, attempt, tasks, native):
    if not tasks or 'graph_scope' not in tasks[0]:
        return native(measurement, attempt)
    root = attempt / 'scope'
    root.mkdir(exist_ok=True)
    timeout = measurement['evaluator'].get('timeout_seconds', 14400)
    with recording(tasks[0]['endpoint'], root / 'http-capture', min(timeout, 3600), validate_response) as endpoint:
        value = load(attempt / 'effective-config.json')
        path = attempt / 'graph-proxy-config.json'
        write(path, {**value, 'api_url': endpoint + '/v1'})
        return native(measurement, attempt, path)


def ledger(root, tasks):
    predicted = []
    for task in tasks:
        stem = task['benchmark'] + '_' + task['subset'] + '.jsonl'
        path = root / 'evalscope/predictions' / task['model_abbr'] / stem
        predicted.extend({**row, 'subset': task['subset']} for row in records(path, 'predictions', task, []))
    joint = {'subset': None, 'output_root': str(root), 'sample_ids': {i for t in tasks for i in t['sample_ids']}}
    return graph.attempts(joint, predicted)


def archive(attempt, tasks, details):
    if not tasks or 'graph_scope' not in tasks[0]:
        return {}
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
    if 'graph_reports' not in details:
        return {}
    results = {}
    for task in details['tasks']:
        ref = details['graph_reports'].get(task['subset'])
        results[task['subset']] = graph.history({**task, 'graph_report': ref})['graph_execution']
    return {'graph_execution': {'subsets': results, 'unattributed_requests': details['unattributed_graph_attempts']}}
