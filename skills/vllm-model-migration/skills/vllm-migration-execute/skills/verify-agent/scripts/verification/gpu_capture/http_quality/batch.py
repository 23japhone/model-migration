"""按原生样本编号和实收 HTTP 响应定位多题 GPU 计分与逐 rank 前向。"""
from hashlib import sha256
import json
import math

from ..offline.driver import rank_set
from ..offline.package import acceptance, frames_at, ref
from ..offline.request import sampling
from ..offline.workload import materialize, scheduler_options, store_frame, submissions
from ..graph.timeline import MissingTrace, timeline
from .scoring import verify_request, verify_transcript
from .session import read, reference


def validate_cases(source):
    cases = source['cases']
    for case in cases:
        sampling(case['generation_config'])
        if not case['prompt_token_ids'] or any(type(i) is not int or i < 0 for i in case['prompt_token_ids']):
            raise ValueError('样本须包含使用实际 chat 模板生成的输入 ID')
    if 'continuous_batching' not in source:
        case, = cases
        return case, None
    flags = scheduler_options(source['continuous_batching'])
    if 'companions' in source['continuous_batching']:
        raise ValueError('GPU HTTP 原生评分需要完整列出全部正式样本')
    if len({(r['subset'], r['sample_id']) for r in cases}) != len(cases) or len(cases) < 2:
        raise ValueError('GPU 正式混批需至少两个唯一的样本')
    return cases[0], {'max_in_flight': flags['max_num_seqs'], 'scheduling_mode': 'async' if flags['async_scheduling'] else 'sync'}


def scored_rows(root, args, count):
    from .seal import unique
    rows, files = {}, {}
    for kind in ('predictions', 'reviews'):
        path = unique(root, f'{kind}/*/{args.dataset}_{args.subset}.jsonl')
        records = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        if len(records) != count or len({r['index'] for r in records}) != count:
            raise ValueError('GPU 原生计分记录不完整或有重复题号')
        rows[kind], = (r for r in records if r['index'] == args.index)
        files[kind] = reference(path)
    path = unique(root, f'reports/*/{args.dataset}.json')
    report = read(path)
    subset = report['execution_summary']['subsets'][args.subset]
    if tuple(subset[k] for k in ('requested','succeeded','errored')) != (count, count, 0) or report['execution_summary']['incomplete']:
        raise ValueError('GPU 原生评分子集未完整执行')
    files['report'] = reference(path)
    return rows['predictions'], rows['reviews'], files


def seal_batch(args, root):
    opt = read(root / 'options.json')
    source = read(args.sample)
    if read(root / 'observed-server.json')['sample'] != reference(args.sample):
        raise ValueError('GPU 评分样本清单已变化')
    cases = [row for row in source['cases'] if row['subset'] == args.subset]
    case, = (r for i,r in enumerate(cases) if r.get('native_index', i) == args.index)
    pred, review, files = scored_rows(args.evalscope.resolve(), args, len(cases))
    response_id = pred['model_output']['id']
    http_path, = (path for path in root.glob('http-*.json') if read(path)['response'].get('id') == response_id)
    key = sha256(response_id.encode()).hexdigest()
    trace = root / 'trace'
    folder = trace / key
    scheduler = read(folder / 'scheduler.json')
    req, usage = verify_transcript(read(http_path), pred, review, scheduler)
    verify_request(req, usage, scheduler, case)
    scored = review['sample_score']
    score = scored['score']['value'][args.metric]
    if scored['sample_id'] != args.index or scored['score']['status'] != 'success' or not math.isfinite(score):
        raise ValueError('GPU 原生评分未绑定成功的目标评审')
    return seal_forwards(root, args, opt, case, folder, trace, response_id, key, scheduler, usage, score, files, http_path)


def graph_evidence(folder, options, events, tokens):
    if not options.get('graph_mode'):
        return {}
    try:
        return timeline(folder, options, events, tokens, ref)
    except (MissingTrace, FileNotFoundError) as error:
        return {'graph_mode':options['graph_mode'], 'graph_status':'insufficient_evidence', 'graph_reason':str(error)}


def seal_forwards(root, args, opt, case, folder, trace, response_id, key, scheduler, usage, score, files, http_path):
    ready = [read(trace / f'ready-{i}.json') for i in range(len(opt['devices']))]
    actual = rank_set(ready, opt['devices'])
    if [r['uuid'] for r in ready] != opt['uuids'] or read(trace/'executor.json') != {'world_size': len(ready), 'output_rank': 0}:
        raise ValueError('GPU 执行器或 worker 设备映射与请求不同')
    opt = {**opt, 'trace_id': key, 'prompt_token_ids': case['prompt_token_ids']}
    tokens = [read(folder / f'accepted-{i}.json')['token_id'] for i in range(usage['completion_tokens'])]
    history = materialize(folder, opt, tokens)
    events = acceptance(folder, opt, tokens)
    for i, event in enumerate(events):
        frames_at(folder, opt, event, opt['prompt_token_ids'] + tokens[:i])
    graph = graph_evidence(folder, opt, events, tokens)
    path = folder / 'quality-report.json'
    store_frame(path, {**graph, **submissions(folder), 'format':'gpu-http-batch-quality-v1', 'sample_id':case['sample_id'], 'subset':args.subset,
               'dataset':args.dataset, 'metric':args.metric, 'score':score, 'response_id':response_id, 'internal_id':scheduler['internal_id'],
               **history, 'scheduling_mode': opt['continuous_batching']['scheduling_mode'],
               'gpu_engine':actual['gpu_engine'], 'output_token_ids':tokens, 'evidence':{**files, 'http':reference(http_path),
               'scheduler':reference(folder / 'scheduler.json'), 'session':reference(root / 'observed-server.json'),
               'options':reference(root/'options.json'), 'executor':reference(trace/'executor.json')},
               'ready':[reference(trace/f'ready-{i}.json') for i in range(len(ready))],
               'forwards':[{'accepted':reference(folder/f"accepted-{i}.json"),
                            'ranks':[reference(folder/f'rank-{rank}'/f'frame-{i}.json') for rank in range(len(ready))]}
                           for i in range(len(tokens))]})
    return path
