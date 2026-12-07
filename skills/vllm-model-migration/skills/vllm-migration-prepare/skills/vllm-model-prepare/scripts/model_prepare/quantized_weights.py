"""核对已声明的 FP8 block scale 与实际 safetensors 元数据。"""
import re

from .weights import safetensor_header


def modelslim_files(names):
    pattern = re.compile(r'quant_model_weights(?:-(\d+)-of-(\d+))?\.safetensors')
    shards = {name:match.groups() for name in names if (match := pattern.fullmatch(name))}
    if not shards:
        return set()
    if len(shards) == 1 and (None, None) in shards.values():
        return set(shards)
    numbered = {(int(i), int(n)) for i,n in shards.values() if i is not None}
    if numbered != {(i+1, len(shards)) for i in range(len(shards))}:
        raise ValueError('ModelSlim 权重分片编号不完整或存在多套权重')
    return set(shards)


def headers(root, names):
    tensors = {}
    for name in names:
        if not name.endswith('.safetensors'):
            continue
        values = safetensor_header(root, name)
        if tensors.keys() & values.keys():
            raise ValueError('多个分片重复声明同一张量')
        tensors.update(values)
    return tensors


def check_blocks(tensors, block):
    if not isinstance(block, list) or len(block) != 2 or any(type(n) != int or n < 1 for n in block):
        raise ValueError('FP8 weight_block_size 需要两个正整数')
    weights = {k:v for k,v in tensors.items() if k.endswith('.weight') and v['dtype'].startswith('F8_')}
    if not weights:
        raise ValueError('声明了 FP8 块量化，缺少可核验的 FP8 权重')
    for name, weight in weights.items():
        check_scale(name, weight, tensors.get(name + '_scale_inv'), block)


def check_scale(name, weight, scale, block):
    shape = weight['shape']
    if len(shape) < 2:
        raise ValueError('块量化权重维数过少：' + name)
    expected = [*shape[:-2], *((n+b-1)//b for n,b in zip(shape[-2:],block))]
    if not scale or scale['shape'] != expected or scale['dtype'] != 'F32':
        raise ValueError('块量化权重缺少匹配的 FP32 逆缩放因子：' + name)


def metadata(root, config, weights, files):
    from migration_contracts.quantization import from_files
    hashes = {row['path']:row['sha256'] for row in files}
    info = from_files(config, root, hashes)
    if not info:
        return {}
    blocks = [c['weight_block_size'] for c in info['configs'].values()
              if c.get('quant_method') == 'fp8' and c.get('weight_block_size') is not None]
    if blocks and weights['files']:
        # 区域间采用不同的 block size 时，在对应 loader 上独立核验。
        if any(block != blocks[0] for block in blocks):
            raise ValueError('多个 FP8 声明的 weight_block_size 不一致')
        check_blocks(headers(root, weights['files']), blocks[0])
    return {'quantization':info}
