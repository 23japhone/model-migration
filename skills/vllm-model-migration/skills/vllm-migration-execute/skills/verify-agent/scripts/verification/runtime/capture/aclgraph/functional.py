"""从部署功能用例的原始响应核验同一服务、同一次生成的实际图回放。"""
from pathlib import Path
from uuid import uuid4

from coordination.runtime.graph_trace import classify, summarize
from ....evidence import read_bound, write_json
from ..tensors import file_ref
from .trace import read_trace


def response_id(row):
    source = row.get('response', {})
    body = read_bound(source)
    raw = file_ref(Path(source['raw_path']), Path(source['path']).parent)
    if raw['sha256'] != source['raw_sha256']:
        raise ValueError('原始 HTTP 响应已变化')
    if row['kind'] == 'stream':
        ids = {event.get('id') for event in body['events']}
        return ids.pop() if len(ids) == 1 else None
    return body.get('id')


def case_ledger(cases, results):
    for case, row in zip(cases, results, strict=True):
        item = {'route': case['route'], 'case_id': case['id'], 'required': case['required']}
        try:
            item['response_id'] = response_id(row)
        except (OSError, ValueError, KeyError, TypeError) as error:
            item['identity_error'] = str(error)
        yield item


def record(request, handoff, results, attempt, manifest):
    from ..service import live
    from ..generation.token_prediction import check_scheduling
    if request.get('worker_capture', {}).get('adapter') != 'msprobe_pytorch_aclgraph':
        return
    try:
        prep = request['_capture_preparation']
        ready = live(handoff, prep, attempt)
        size = len(request['npu']['devices'])
        root = Path(prep['config']['path']).parent
        scheduling = check_scheduling(root, ready, size)
    except (RuntimeError, ValueError, KeyError, OSError, TypeError) as error:
        reason = str(error)
        lookup = lambda _: {'status': 'missing', 'reason': reason}
    else:
        def lookup(identifier):
            try:
                trace = read_trace(root, identifier, ready, scheduling)
                path = attempt / ('case-graph-' + uuid4().hex + '.json')
                write_json(path, trace)
                return {'status': classify(trace, trace['status'] == 'completed'), 'trace': file_ref(path, attempt)}
            except (OSError, KeyError, IndexError, ValueError, RuntimeError, TypeError) as error:
                return {'status': 'missing', 'reason': str(error)}

    ledger = list(case_ledger(request['cases'], results))
    outcome = summarize(ledger, lookup)
    for case, row in zip(ledger, outcome['requests'], strict=True):
        row.update(case_id=case['case_id'], required=case['required'])
    required = [r for r in outcome['requests'] if r['required']]
    manifest['detailed_report']['graph_execution'] = outcome
    verdict = 'pass' if required and all(r['status'] == 'verified' for r in required) else 'fail'
    if request.get('model', {}).get('quantization') and verdict == 'fail' and all(r['status'] != 'fallback' for r in required):
        verdict = 'not_evaluated'
    manifest['conclusions']['graph_execution'] = verdict
