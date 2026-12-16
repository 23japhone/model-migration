"""复核 GPU 实际编译配置、批描述符和每个 rank 的 CUDA replay 对象。"""
import re

from alignment.request import fields


class MissingTrace(ValueError):
    """预测仍可用，但图重放的覆盖记录不完整。"""


def configuration(record):
    engine = record.get('gpu_engine',{})
    if not isinstance(engine,dict):
        raise ValueError('GPU 引擎配置无效')
    config = engine.get('compilation_config')
    if config is None and 'graph_mode' not in record and 'graph_forwards' not in record:
        return None
    if config is None or 'graph_mode' not in record:
        raise MissingTrace('缺少图模式或编译配置')
    return checked_configuration(config, record['graph_mode'], engine.get('vllm'))


def checked_configuration(config, mode, version):
    if version is None:
        raise MissingTrace('缺少引擎版本')
    fields(config, ('cudagraph_mode','cudagraph_capture_sizes'))
    if mode not in ('FULL','PIECEWISE') or mode != config['cudagraph_mode']:
        raise ValueError('GPU 图索引和实际引擎的图模式不符')
    if version != '0.20.2':
        raise ValueError('GPU 图证据缺少已核验的实际 vLLM 版本')
    sizes = config['cudagraph_capture_sizes']
    if not isinstance(sizes,list) or not sizes or not all(type(n) is int and n > 0 for n in sizes):
        raise ValueError('GPU 图配置缺少有效捕获尺寸')
    return config


def descriptor(data, count, sizes, members=None):
    fields(data, ('num_tokens','num_reqs','uniform','has_lora','num_active_loras'))
    size, requests = data['num_tokens'], data['num_reqs']
    if type(size) is not int or size not in sizes or size < count:
        raise ValueError('GPU 图描述符缺少覆盖本次输入的有效捕获尺寸')
    minimum, maximum = (1, 1) if members is None else (members, size)
    if requests is not None and (type(requests) is not int or not minimum <= requests <= maximum):
        raise ValueError('GPU 图描述符的请求容量与实际批次不符')
    if type(data['uniform']) is not bool or type(data['has_lora']) is not bool or type(data['num_active_loras']) is not int:
        raise ValueError('GPU 图批描述符缺少具体运行时类型')
    if data['has_lora'] or data['num_active_loras'] != 0:
        raise ValueError('GPU 图批描述符标记未绑定的 LoRA')
    return tuple(sorted(data.items()))


def require_trace(graph):
    if graph is None:
        raise MissingTrace('缺少图回放记录')
    if not isinstance(graph, dict):
        raise ValueError('GPU 图回放记录格式无效')
    if graph.get('descriptor') is None or graph.get('replays') in (None, []):
        raise MissingTrace('缺少图回放描述符或 replay 记录')
    fields(graph, ('mode','descriptor','replays'))


def verify(graph, count, config, graph_keys, members=None):
    require_trace(graph)
    mode = config['cudagraph_mode']
    if graph['mode'] != mode:
        raise ValueError('GPU 实际前向回退或使用不同图模式')
    batch = descriptor(graph['descriptor'], count, config['cudagraph_capture_sizes'], members)
    events = graph['replays']
    if not isinstance(events,list) or (mode == 'FULL' and len(events) != 1):
        raise ValueError('GPU 前向缺少实际 CUDA replay 或整图次数不符')
    seen = set()
    for n,event in enumerate(events):
        fields(event, ('ordinal','graph_id','piece_index','piece_count'))
        expected = {'ordinal':n,'piece_index':n,'piece_count':len(events)}
        if any(type(event[k]) is not int or event[k] != v for k,v in expected.items()):
            raise ValueError('GPU 未按编译图段顺序完整 replay')
        identity = event['graph_id']
        if not isinstance(identity,str) or not re.fullmatch('0x[1-9a-f][0-9a-f]*',identity) or identity in seen:
            raise ValueError('GPU 前向的 CUDA 图对象标识缺失或重复')
        seen.add(identity)
        key = (batch,n)
        if graph_keys.setdefault(identity,key) != key or graph_keys.setdefault(key,identity) != identity:
            raise ValueError('GPU rank 内批描述符或图段的 CUDA 图对象发生变化')
    return (batch,len(events))
