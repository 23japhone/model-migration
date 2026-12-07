"""按引擎接受记录、所有 rank 同一实际前向和最终响应封存可搬运的 GPU 证据。"""
import hashlib
import json

from ...runtime.capture.adapters.alignment.manifest import write_native_index
from ..graph.timeline import MissingTrace, timeline
from ..record import write_json


def read(path):
    return json.loads(path.read_bytes())


def ref(path, root):
    return {'path':str(path.relative_to(root)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def verified_reply(options, reply):
    from ...runtime.capture.generation.token_prediction import termination
    if not reply.finished or list(reply.prompt_token_ids) != options['prompt_token_ids']:
        raise ValueError('GPU 最终响应未结束或与冻结的 prompt 不符')
    choice, = reply.outputs
    if choice.finish_reason not in ('length', 'stop'):
        raise ValueError('GPU 请求异常结束：' + str(choice.finish_reason))
    return list(choice.token_ids), termination(choice.finish_reason, choice.stop_reason)


def acceptance(folder, options, tokens):
    if len(list(folder.glob('accepted-*.json'))) != len(tokens):
        raise ValueError('GPU 调度器实际接受事件和最终响应数量不同')
    events = [read(folder / f'accepted-{index}.json') for index in range(len(tokens))]
    for index, (token, event) in enumerate(zip(tokens, events)):
        if (event['trace_id'], event['output_index'], event['token_id']) != (options['trace_id'], index, token):
            raise ValueError('GPU 最终响应与调度器实际接受记录不同')
    if not events or len({e['internal_id'] for e in events}) != 1:
        raise ValueError('GPU 单题缺少唯一请求的实际接受记录')
    if len({e['forward_id'] for e in events}) != len(events):
        raise ValueError('GPU 多个输出位置引用同一物理前向')
    return events


def frames_at(folder, options, event, prefix, *, allow_missing_peers=False):
    index = event['output_index']
    frames = []
    for rank, device in enumerate(options['devices']):
        path = folder / f'rank-{rank}' / f'frame-{index}.json'
        if allow_missing_peers and rank and not path.exists():
            continue
        frame = read(path)
        expected = {k:event[k] for k in ('trace_id','internal_id','forward_id','output_index')}
        if any(frame.get(k) != v for k, v in {**expected,'rank':rank,'device':device}.items()):
            raise ValueError('GPU rank 原始前向与调度器接受事件不一致')
        frames.append(frame)
    for key in ('positions','input_ids','logits_indices'):
        if any(row[key] != frames[0][key] for row in frames[1:]):
            raise ValueError('GPU TP rank 的前向输入和有效输出行不同')
    verify_prediction(frames,event,prefix)
    return frames


def verify_prediction(frames, event, prefix):
    if any('prediction' in frame for frame in frames[1:]):
        raise ValueError('GPU 非输出 rank 出现额外的全词表预测')
    source = frames[0]
    positions = source['positions']
    if not positions or positions != list(range(positions[0],len(prefix))):
        raise ValueError('GPU 预测行位置与调度器实际接受前缀不同')
    if prefix[positions[0]:] != source['input_ids'] or source['logits_indices'] != [len(positions)-1]:
        raise ValueError('GPU 实际预测行输入不属于同一已接受前文')
    pred = source['prediction']
    if pred['token_id'] != event['token_id']:
        raise ValueError('GPU 输出 rank 的候选不同于调度器实际接受的 Token')


def global_prediction(frame):
    pred = frame['prediction']
    return {**pred, **{k:{**pred[k], 'path':'rank-0/' + pred[k]['path']} for k in ('raw_logits','processed_probs')}}


def topology(options):
    devices = options['devices']
    return {'tp_size':len(devices), 'devices':devices}


def seal_token(folder, options, reply):
    tokens, stop = verified_reply(options, reply)
    events = acceptance(folder, options, tokens)
    predictions, native = [], []
    for index, event in enumerate(events):
        prefix = options['prompt_token_ids'] + tokens[:index]
        frames = frames_at(folder, options, event, prefix, allow_missing_peers=True)
        predictions.append(global_prediction(frames[0]))
        paths = [folder/f'rank-{rank}'/f'frame-{index}.json' for rank in range(len(options['devices']))]
        native.append({'forward_id':event['forward_id'], 'accepted':ref(folder/f'accepted-{index}.json',folder),
                       'ranks':[ref(path,folder) if path.is_file() else None for path in paths]})
    fields = {k:[p[k] for p in predictions] for k in ('raw_logits','processed_probs')}
    graphs = {}
    if options.get('graph_mode'):
        try:
            graphs = timeline(folder, options, events, tokens, ref)
        except (FileNotFoundError, MissingTrace):
            graphs = {'graph_mode': options['graph_mode']}
    return {**options['case'], **graphs, **fields,
            'prompt_token_ids':options['prompt_token_ids'], 'output_token_ids':tokens,
            'stop_reason':stop, 'topology':topology(options), 'native_forwards':native}


def rank_package(directory, opt, base, frame):
    rank = frame['rank']
    root = directory / f'rank-{rank}'
    rows = frame['tensors']
    keys = ('input_ids','positions','logits_indices','output_index','trace_id','internal_id','rank','device')
    execution = {**{k:frame[k] for k in keys}, 'phase':base['phase'], 'mode':'eager', 'batch_size':1,
                 'world_size':len(opt['devices']), 'synchronous':True, 'versions':opt['versions']}
    original = root / f"frame-{frame['output_index']}.json"
    native = write_native_index(root, 'gpu', opt['plan_sha256'], frame['forward_id'], execution, rows, ref(original,root))
    planned = {(c['id'], s['id']) for c in opt['plan']['calls'] for s in c['slots']}
    actual = {(row['call'], row['slot']) for row in rows}
    complete = actual == planned and not frame['errors'] and len(rows) == len(actual)
    child = {**base, 'format':'tensor-bundle-v1', 'rank':rank, 'forward_id':frame['forward_id'],
             'native_index':native, 'tensors':rows, 'errors':frame['errors'], 'status':'complete' if complete else 'incomplete',
             'capture_seconds':frame['capture_seconds'], 'tensor_bytes':sum((root/r['path']).stat().st_size for r in rows)}
    if 'prediction' in frame:
        child['prediction'] = frame['prediction']
        child['prediction_bytes'] = sum((root/frame['prediction'][k]['path']).stat().st_size for k in ('raw_logits','processed_probs'))
    path = root / 'tensor-bundle.json'
    write_json(path, child)
    return {'rank':rank,'forward_id':frame['forward_id'],'package':ref(path,directory)}, complete


def seal_tensor(folder, options, reply):
    tokens, _ = verified_reply(options, reply)
    events = acceptance(folder, options, tokens)
    plan = options['plan']
    if len(events) < plan['position']:
        raise ValueError('实际请求在目标 Token 之前结束')
    if options['prompt_token_ids'] + tokens[:plan['position']-1] != plan['prefix_token_ids']:
        raise ValueError('实际 GPU 前文与定向计划不同')
    frames = frames_at(folder, options, events[plan['position']-1], plan['prefix_token_ids'])
    base = {k:plan[k] for k in ('case','position','phase','model_identity','prompt_token_ids','prefix_token_ids')}
    base.update(plan_sha256=options['plan_sha256'], hardware='gpu',
                trace_id=options['trace_id'])
    if 'gpu_engine' in options:
        base['gpu_engine'] = options['gpu_engine']
    entries = [rank_package(folder,options,base,frame) for frame in frames]
    if len(entries) == 1:
        return folder / 'rank-0' / 'tensor-bundle.json', entries[0][1]
    path = folder / 'tensor-package.json'
    write_json(path, {**base, 'format':'tensor-capture-package-v2', 'topology':topology(options),
                      'forward_id':frames[0]['forward_id'], 'output_rank':0, 'world_size':len(frames),
                      'status':'complete' if all(ok for _,ok in entries) else 'incomplete',
                      'accepted':ref(folder / f"accepted-{plan['position']-1}.json",folder),
                      'prediction':global_prediction(frames[0]), 'ranks':[entry for entry,_ in entries]})
    return path, all(complete for _,complete in entries)
