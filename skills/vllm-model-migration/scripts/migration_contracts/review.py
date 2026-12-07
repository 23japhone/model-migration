"""复核回执关联原始用例、判断、HTTP/SSE 字节及交接身份。"""
import json
from pathlib import Path

from task_assets import sha256


def snapshot(raw, judgments):
    from .quantized_receipt import check
    check(raw)
    cases = raw['detailed_report']['cases']
    paths = raw['evidence']
    case_file = Path(paths['cases'])
    if json.loads(case_file.read_text()) != cases:
        raise ValueError('原始用例清单已变化')
    responses = bind_responses(raw, judgments, cases)
    handoff = sha256(paths['handoff'])
    if handoff != raw['detailed_report']['handoff_sha256']:
        raise ValueError('复核绑定的部署交接已变化')
    return {'format': 'semantic-review-binding-v1', 'responses': responses,
            'cases': sha256(case_file), 'inputs': sha256(paths['inputs']), 'handoff': handoff}


def bind_responses(raw, judgments, cases):
    planned = {row['id']: row['kind'] for row in raw['inputs']['cases'] if row.get('required') is True}
    required = [row for row in cases if row.get('required') is True]
    if len(required) != len(planned) or {row['id']: row['kind'] for row in required} != planned:
        raise ValueError('必需用例与原始验证请求不一致')
    responses = {}
    pending = set()
    for row in required:
        if row['protocol'] != 'pass' or row['semantic'] not in ('pass', 'review_required'):
            raise ValueError('原始用例存在未通过项')
        response = row['response']
        for name, digest in [('path', 'sha256'), ('raw_path', 'raw_sha256')]:
            path = response[name]
            actual = sha256(path)
            if actual != response[digest]:
                raise ValueError('复核绑定的响应内容发生变化')
            responses[path] = actual
        if row['semantic'] == 'review_required':
            pending.add(row['id'])
            check_judgment(judgments.get(row['id']), response['sha256'])
    if pending != set(judgments):
        raise ValueError('语义判断覆盖范围不一致')
    return responses


def check_judgment(value, digest):
    if not isinstance(value, dict) or set(value) != {'verdict', 'reason', 'response_sha256'}:
        raise ValueError('每个待复核用例都须有完整判断')
    if value['verdict'] != 'pass' or not str(value['reason']).strip() or value['response_sha256'] != digest:
        raise ValueError('未通过语义复核或判断未绑定实际响应')


def confirm(raw, review):
    proof = review['detailed_report']['evidence_binding']
    if snapshot(raw, review['inputs']['cases']) != proof:
        raise ValueError('复核所依据的原始证据已变化')


def service_receipt(migration):
    return migration.get('review_bound') or migration.get('review_revalidated') or migration['tasks']['verify']['receipt']
