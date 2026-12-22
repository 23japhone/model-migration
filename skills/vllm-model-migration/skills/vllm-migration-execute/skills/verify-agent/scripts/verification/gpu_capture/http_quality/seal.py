"""封存单题原生评分、同一 HTTP 请求和每个 rank 的原图执行回执。"""
from pathlib import Path

from ..graph.timeline import timeline
from ..offline.driver import rank_set
from ..offline.package import acceptance, frames_at, ref
from ..record import write_json
from .assets import validate_runtime_files
from .scoring import verify_score
from .session import manifest_id, read, reference


def unique(folder, pattern):
    path, = folder.glob(pattern)
    return path


def load_inputs(args, root):
    files = {'session':root/'observed-server.json', 'options':root/'options.json', 'executor':root/'executor.json', 'scheduler':root/'scheduler.json',
             'sample':args.sample, 'http':unique(root, 'http-*.json')}
    scores = args.evalscope.resolve()
    paths = {'report':f'reports/*/{args.dataset}.json', 'prediction':f'predictions/*/{args.dataset}_{args.subset}.jsonl',
             'review':f'reviews/*/{args.dataset}_{args.subset}.jsonl'}
    files.update({k:unique(scores,p) for k,p in paths.items()})
    return files, {k:read(p) for k,p in files.items()}


def sample_score(args, data):
    opt, scheduler = data['options'], data['scheduler']
    source = data['sample']
    if data['session']['sample'] != reference(args.sample):
        raise ValueError('原生评分会话的预期样本原件或 SHA256 改变')
    if manifest_id(opt['model_files']) != opt['model_identity'] or manifest_id(source['model_files']) != source['model_identity']:
        raise ValueError('模型身份与文件清单摘要不同')
    validate_runtime_files(source['model_files'], opt['model_files'])
    case, = source['cases']
    if (any(case[k] != v for k,v in opt['case'].items()) or case['prompt_token_ids'] != opt['prompt_token_ids']
            or case['subset'] != args.subset):
        raise ValueError('原生评分的样本或运行时模型文件与指定样本不同')
    row = {**opt, 'generation_config':case['generation_config']}
    score, count = verify_score(data['http'], data['prediction'], data['review'], data['report'], scheduler, row,
                                subset=args.subset, metric=args.metric, index=args.index)
    return score, count, case


def executed_graph(root, data, count):
    opt, scheduler = data['options'], data['scheduler']
    trace = root/'trace'
    if Path(opt['folder']) != trace or data['executor'] != {'world_size':len(opt['devices']), 'output_rank':0}:
        raise ValueError('GPU 评分会话和实际执行拓扑不一致')
    ready = [read(trace/f'ready-{i}.json') for i in range(len(opt['devices']))]
    actual = rank_set(ready, opt['devices'])
    if [r['uuid'] for r in ready] != opt['uuids']:
        raise ValueError('GPU 实际使用设备与请求的物理 UUID 不同')
    if actual['gpu_engine']['compilation_config']['cudagraph_mode'] != opt['graph_mode']:
        raise ValueError('GPU worker 实际模式与请求图模式不同')
    tokens = [read(trace/f'accepted-{i}.json')['token_id'] for i in range(count)]
    accepted = acceptance(trace, opt, tokens)
    if accepted[0]['internal_id'] != scheduler['internal_id']:
        raise ValueError('本次评分请求与图前向的引擎内部 ID 不同')
    for i,event in enumerate(accepted):
        frames_at(trace, opt, event, opt['prompt_token_ids']+tokens[:i])
    graph = timeline(trace, opt, accepted, tokens, ref)
    return graph, actual, tokens


def seal(args):
    root = args.capture.resolve()
    if 'continuous_batching' in read(root / 'options.json'):
        from .batch import seal_batch
        return seal_batch(args, root)
    files, data = load_inputs(args, root)
    opt, scheduler, source = data['options'], data['scheduler'], data['sample']
    score, count, case = sample_score(args, data)
    graph, actual, tokens = executed_graph(root, data, count)
    trace = root/'trace'
    result = {**graph, 'format':'gpu-http-quality-graph-v1', 'dataset':args.dataset, 'subset':args.subset,
              'sample_id':case['sample_id'], 'evalscope_index':args.index, 'metric':args.metric, 'score':score,
              'response_id':scheduler['external_id'], 'internal_id':scheduler['internal_id'],
              'prompt_tokens':len(opt['prompt_token_ids']), 'output_token_ids':tokens,
              'gpu_engine':actual['gpu_engine'], 'rank_count':len(opt['devices']), 'trace_root':str(trace),
              'runtime_model_identity':opt['model_identity'], 'sample_model_identity':source['model_identity'],
              'extra_sample_files':sorted(source['model_files'].keys()-opt['model_files'].keys()),
              'ready':[reference(trace/f'ready-{i}.json') for i in range(len(opt['devices']))],
              'evidence':{k:reference(p) for k,p in files.items()}}
    dest = root/'quality-graph.json'
    write_json(dest, result)
    return dest
