"""封存本次原生计分响应、请求字节和服务端混批轨迹。"""
from pathlib import Path

from ...evidence import bound, load, write
from ...quality.protocol import ref
from ...token_run.capture import invoke
from .graph import attempts
from .results import records


def archive(task):
    root = Path(task['output_root'])
    folder = root / 'http-capture'
    raw = load(folder / 'index.json')['requests']
    stem = task['benchmark'] + '_' + task['subset'] + '.jsonl'
    predicted = records(root / 'evalscope' / 'predictions' / task['model_abbr'] / stem, 'predictions', task, [])
    return archive_rows(root, task['batch_scope'], attempts(task, predicted), raw)


def archive_rows(root, scope, attempted, raw):
    folder = root / 'http-capture'
    rows = []
    for row, http in zip(attempted, raw, strict=True):
        item = {**row, 'arrival_ns': http.get('arrival_ns')}
        rows.append(item)
        try:
            body, = [folder / name for name in http['files'] if Path(name).name == 'request.bin']
            item['request'] = ref(body)
            if item['request']['sha256'] != http['files'][str(body.relative_to(folder))] or row.get('identity_error'):
                raise ValueError('评分题目或 HTTP 请求原件身份不符')
            query = {'operation': 'batch-trace', 'source': scope['deployment'],
                     'response_id': row['response_id']}
            item['trace'] = invoke(root, query)['batch_trace']
            observed = bound(item['trace'])
            if (observed['response_id'] != row['response_id'] or observed['deployment'] != query['source']
                    or observed['policy'] != scope['policy']):
                raise ValueError('混批轨迹不属于该次响应')
            item['internal_id'] = observed['internal_id']
            item['shared'] = observed['shared']
            item['overlap'] = observed['overlap']
            item['membership_changed'] = bool(observed['membership_changes'])
            item['errors'] = observed['errors']
        except (ValueError, RuntimeError, KeyError, OSError, TypeError) as error:
            item['errors'] = [str(error)]
    path = root / 'batch-evidence.json'
    write(path, {'scope': scope, 'requests': rows})
    return ref(path)


def history(task):
    if 'batch_scope' not in task:
        return {}
    try:
        reference = task['batch_report']
        value = bound(reference)
        if value['scope'] != task['batch_scope']:
            raise ValueError('批次归档部署来源不同')
        return {'continuous_batching': reference}
    except (ValueError, KeyError, OSError, TypeError) as error:
        return {'continuous_batching': {'reason': str(error)}}
