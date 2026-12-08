"""在真实 loader 调用期间绑定镜像的量化配置、返回的实现和目标模块。"""
from contextlib import contextmanager
from functools import wraps


@contextmanager
def selections(runner):
    config = getattr(runner.vllm_config, 'quant_config', None)
    resolved = {}
    if not callable(getattr(config, 'get_quant_method', None)):
        yield resolved
        return
    cls = type(config)
    own = vars(cls).get('get_quant_method')
    select = cls.get_quant_method

    @wraps(select)
    def observed(self, *args, **kwargs):
        method = select(self, *args, **kwargs)
        layer = args[0] if args else kwargs.get('layer')
        if self is config and layer is not None:
            prefix = args[1] if len(args) > 1 else kwargs.get('prefix')
            resolved[id(layer)] = (method, prefix)
        return method

    try:
        cls.get_quant_method = observed
    except (AttributeError, TypeError):
        yield resolved
        return
    try:
        yield resolved
    finally:
        if own is None:
            del cls.get_quant_method
        else:
            cls.get_quant_method = own
