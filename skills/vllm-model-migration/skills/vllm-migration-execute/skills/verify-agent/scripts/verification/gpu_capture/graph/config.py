"""固定 CUDA 图预测支持的执行器与编译配置。"""
from importlib.metadata import version


def graph_mode(config, tensor=False):
    if 'compilation_config' not in config:
        return None
    compilation = config['compilation_config']
    if not isinstance(compilation, dict) or set(compilation) - {'cudagraph_mode','cudagraph_capture_sizes'}:
        raise ValueError('GPU compilation_config 支持 cudagraph_mode 和 cudagraph_capture_sizes')
    mode = compilation.get('cudagraph_mode')
    if mode not in ('FULL','PIECEWISE') or tensor:
        raise ValueError('GPU 图采集需要 FULL 或 PIECEWISE 的 Token 预测请求')
    if version('vllm') != '0.20.2':
        raise ValueError('CUDA 图观察器仅核验 vLLM 0.20.2')
    return mode


def worker_mode(runner, options):
    mode = options.get('graph_mode')
    if runner.model_config.enforce_eager != (mode is None):
        raise ValueError('实际 GPU worker 的 Eager/图模式与请求不同')
    if mode:
        actual = runner.vllm_config.compilation_config.cudagraph_mode.name
        if actual != mode:
            raise ValueError(f'GPU worker 实际为 {actual}，与指定 {mode} 不同')
