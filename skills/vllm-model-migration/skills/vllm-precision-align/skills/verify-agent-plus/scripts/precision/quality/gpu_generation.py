"""还原固定版 vLLM Chat API 的模型默认采样项与逐题输出预算。"""
import json
from pathlib import Path

from ..evidence import load


def model_defaults(model, selector):
    if selector == 'vllm':
        return {}
    if isinstance(selector, dict):
        matches = [name for name, digest in model['files'].items() if digest == selector.get('sha256')]
        if len(matches) != 1:
            raise ValueError('服务端 generation_config 文件未绑定到模型交付')
        return load(Path(model['root']) / matches[0])
    if selector != 'auto':
        raise ValueError('服务端生成默认值来源不明确')
    from transformers import AutoConfig, GenerationConfig
    if 'generation_config.json' in model['files']:
        return GenerationConfig.from_pretrained(model['root'], local_files_only=True).to_diff_dict()
    config = AutoConfig.from_pretrained(model['root'], local_files_only=True, trust_remote_code=False)
    return GenerationConfig.from_model_config(config).to_diff_dict()


def defaults(request):
    flags = request['server_generation']
    if '--config' in flags or '--logits-processors' in flags:
        raise ValueError('未核实自定义服务配置的采样默认值')
    selector = flags.get('--generation-config', 'auto')
    merged = model_defaults(request['model'], selector)
    overrides = flags.get('--override-generation-config', {})
    if isinstance(overrides, str):
        overrides = json.loads(overrides)
    merged.update(overrides)
    params = {k: merged[k] for k in ('temperature','repetition_penalty','top_k','top_p','min_p') if k in merged}
    cap = merged.get('max_new_tokens')
    force = cap if isinstance(selector, dict) else overrides.get('max_new_tokens')
    return params, cap, force


def effective(declared, defaults, input_length, context_limit, version):
    params, fallback, forced = defaults
    values = {**params, **{k:v for k,v in declared.items() if v is not None}}
    maximum = values.get('max_tokens')
    if maximum is None and str(version).split('+')[0] != '0.20.2':
        raise ValueError('缺少已核实版本的服务端默认输出预算')
    if context_limit is None and maximum is None:
        raise ValueError('原始服务没有记录可用于恢复输出预算的上下文长度')
    caps = [forced, maximum if maximum is not None else fallback]
    if context_limit is not None:
        caps.append(context_limit - input_length)
    values['max_tokens'] = min(v for v in caps if v is not None)
    if type(values['max_tokens']) is not int or values['max_tokens'] < 1:
        raise ValueError('GPU 重放没有有效的输出预算')
    return values
