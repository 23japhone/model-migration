"""核对三遍唯一全词表预测的调度接受事件、实际输出 worker 和同一组向量字节。"""
from pathlib import Path

from ...token_vectors import step_vectors
from .. import native
from ..artifacts import tensor_path
from ..contract import natural


def check_global(index, size):
    value = index.value
    if type(value.get('world_size')) is not int or value['world_size'] != size:
        raise ValueError('采集索引 world_size 与计划不同')
    # 当前支持的单机纯 TP executor 在 rank 0 交付采样结果。
    if not natural(value.get('output_rank')) or value['output_rank'] != 0:
        raise ValueError('采集索引与已核验的 executor 输出 rank 0 不符')
    if not isinstance(value.get('forward_id'), str) or not value['forward_id']:
        raise ValueError('采集索引缺少 scheduler forward_id')
    event = native.relative_json(index, value['accepted'])
    expected = {'forward_id':value['forward_id'], 'output_index':value['position']-1,
                'token_id':value['prediction']['token_id']}
    if any(event.get(k) != v for k,v in expected.items()) or event.get('trace_id',value['trace_id']) != value['trace_id']:
        raise ValueError('TP 接受事件与索引的前向、输出位置或接受 Token 不同')
    return event


def worker_vectors(child, origin):
    local = child.value['prediction']
    if 'prediction' in origin:
        if local != origin['prediction']:
            raise ValueError('输出 worker 的预测与子包不符')
        return
    if origin.get('targeted') is not True or origin.get('profile') != 'tensor_alignment' or origin['candidate'] != local['token_id']:
        raise ValueError('NPU 原始目标前向没有对应的采样结果')
    for key, name in (('raw_logits','raw'), ('processed_probs','processed_probs')):
        meta, ref = origin[name], local[key]
        if (meta['file'],meta['size'],meta['dtype'].removeprefix('torch.')) != (ref['path'],ref['size'],ref['dtype']):
            raise ValueError('输出 worker 的有效预测行、dtype 或词表大小与子包不符')


def output(index, child, origin, event, plan):
    local = child.value['prediction']
    worker_vectors(child, origin)
    if origin['internal_id'] != event['internal_id'] or local['token_id'] != event['token_id']:
        raise ValueError('输出 worker 的请求或候选与调度器接受事件不同')
    global_row = index.value['prediction']
    for key in ('raw_logits','processed_probs'):
        lhs, rhs = global_row[key], local[key]
        if isinstance(rhs, dict):
            if tensor_path(index, lhs) != tensor_path(child, rhs) or {**lhs, 'path':rhs['path']} != rhs:
                raise ValueError('全局预测未绑定到输出 worker 的同一份实际文件')
        elif lhs != rhs:
            raise ValueError('全局预测与输出 worker 的向量不同')
    raw, probabilities = step_vectors(local['raw_logits'], local['processed_probs'], Path(child.ref['path']).parent)
    token = event['token_id']
    if not natural(token) or len(raw) != plan['vocab_size'] or token >= len(raw) or probabilities[token] != max(probabilities):
        raise ValueError('全词表大小或 greedy 采样结果不符')
