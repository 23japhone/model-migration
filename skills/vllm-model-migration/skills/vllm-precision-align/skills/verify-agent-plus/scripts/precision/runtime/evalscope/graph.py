"""EvalScope 的原生样本、HTTP 尝试和图重放按真实响应身份关联。"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from urllib.parse import quote, urlsplit

from ...contract import release_skill  # 载入独立评测进程的总 Skill 路径。
from coordination.runtime import graph_trace, sources


@contextmanager
def sample_headers(endpoint):
    """在独立评测进程中，仅向本次回环代理传当前样本编号，包括 SDK 重试。"""
    from unittest.mock import patch
    from httpx import Client, AsyncClient
    from evalscope.api.benchmark import DefaultDataAdapter
    current = ContextVar('evalscope_graph_sample', default=None)
    run, send, async_send = DefaultDataAdapter.run_inference, Client.send, AsyncClient.send
    server = urlsplit(endpoint)

    @wraps(run)
    def inference(adapter, model, sample, *args, **kwargs):
        marker = current.set((sample.id, getattr(sample, 'subset_key', None)))
        try:
            return run(adapter, model, sample, *args, **kwargs)
        finally:
            current.reset(marker)

    def mark(request):
        if (current.get() is not None and request.url.host == server.hostname and request.url.port == server.port
                and request.url.path in graph_trace.GENERATE):
            identifier, subset = current.get()
            if identifier is not None:
                request.headers['X-EvalScope-Sample-Id'] = str(identifier)
            if subset:
                request.headers['X-EvalScope-Subset'] = quote(str(subset), safe='')

    def sending(client, request, *args, **kwargs):
        mark(request)
        return send(client, request, *args, **kwargs)

    async def async_sending(client, request, *args, **kwargs):
        mark(request)
        return await async_send(client, request, *args, **kwargs)

    with patch.object(DefaultDataAdapter, 'run_inference', inference), patch.object(Client, 'send', sending), \
            patch.object(AsyncClient, 'send', async_sending):
        yield


def attempts(task, predictions):
    from ...http_evidence import raw_files
    folder = Path(task['output_root']) / 'http-capture'
    records = sources.read(folder / 'index.json')['requests']
    by_id = {row['model_output'].get('id'): (row.get('subset', task['subset']), row['id']) for row in predictions}
    counts = Counter(row['model_output'].get('id') for row in predictions)
    for record in records:
        item = {'route': record['route'], 'http_status': record.get('status'), 'subset': record.get('subset', task['subset']),
                'scored_response': False}
        sample = record.get('sample_id')
        try:
            _, response = raw_files(folder, record, {})
            response_id = response.get('id')
            if isinstance(response_id, str) and response_id:
                item['response_id'] = response_id
                if counts[response_id] == 1:
                    item['scored_response'] = True
                    subset, owner = by_id[response_id]
                    if ((sample is not None and sample != owner) or
                            (item['subset'] is not None and item['subset'] != subset)):
                        item['identity_error'] = '代理样本编号与原生预测不符'
                    item['subset'], sample = subset, owner
                elif counts[response_id] > 1:
                    item['identity_error'] = '原生预测重复使用响应编号'
        except (ValueError, KeyError, OSError, TypeError) as error:
            item['identity_error'] = str(error)
        if sample in task['sample_ids']:
            item['sample_id'] = sample
        yield item


def archive(task):
    from .results import records
    root = Path(task['output_root'])
    dest = root / 'graph-evidence.json'
    scope = task['graph_scope']
    try:
        stem = task['benchmark'] + '_' + task['subset'] + '.jsonl'
        path = root / 'evalscope' / 'predictions' / task['model_abbr'] / stem
        predicted = records(path, 'predictions', task, [])
        ledger = list(attempts(task, predicted))
        result = graph_trace.summarize(ledger, lambda key: graph_trace.read(scope, key, root / 'graph-replays'))
        result.update(sample_coverage(task, result['requests']))
    except (OSError, KeyError, ValueError, TypeError) as error:
        result = {'reason': str(error), 'requests': [], 'unverified_samples': task['sample_ids']}
    import json
    dest.write_text(json.dumps({**result, 'scope': scope}, ensure_ascii=False), encoding='utf-8')
    return sources.ref(dest)


def sample_coverage(task, requests):
    linked = {row.get('sample_id') for row in requests if row['status'] == 'verified' and row.get('scored_response') is True}
    return {'unverified_samples': [i for i in task['sample_ids'] if i not in linked]}


def scored_rows(rows, predictions):
    if predictions is None:
        return rows
    ids = [p['model_output'].get('id') for p in predictions]
    unique = Counter(value for value in ids if isinstance(value, str))
    owners = {(p['id'], key) for p, key in zip(predictions, ids) if isinstance(key, str) and unique[key] == 1}
    return [{**row, 'scored_response': (row.get('sample_id'), row.get('response_id')) in owners} for row in rows]


def history(task, predictions=None):
    if 'graph_scope' not in task:
        return {}
    try:
        content = sources.bound(task['graph_report'])
        if content['scope'] != task['graph_scope']:
            raise ValueError('图回执部署来源发生变化')
        rows = [graph_trace.recheck(row, content['scope']) for row in scored_rows(content['requests'], predictions)]
        counts = graph_trace.count_statuses(rows)
        return {'graph_execution': {**content, 'requests': rows, 'counts': counts, **sample_coverage(task, rows)}}
    except (KeyError, ValueError, TypeError, OSError) as error:
        return {'graph_execution': {'status': 'missing', 'reason': str(error), 'unverified_samples': task['sample_ids']}}
