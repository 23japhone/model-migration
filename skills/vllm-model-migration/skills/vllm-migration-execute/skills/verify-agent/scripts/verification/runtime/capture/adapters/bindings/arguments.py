from functools import wraps
from inspect import Parameter, signature


def observe_arguments(function, *fields):
    """Resolve observer inputs once. The wrapper passes the caller's original args through."""
    parameters = signature(function)
    missing = set(fields) - parameters.parameters.keys()
    if missing:
        raise ValueError(f'{function.__qualname__} 缺少观察字段 {sorted(missing)}')

    @wraps(function)
    def read(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        bound.apply_defaults()
        return tuple(bound.arguments[name] for name in fields)
    return read


def request_after(function, *required):
    # A renamed request is usable only when its identity fields uniquely identify one argument.
    parameters = signature(function)

    def read(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        values = []
        for key, value in bound.arguments.items():
            kind = parameters.parameters[key].kind
            if kind is Parameter.VAR_KEYWORD:
                values.extend(value.values())
            elif kind is Parameter.VAR_POSITIONAL:
                values.extend(value)
            elif key not in ('self', 'cls'):
                values.append(value)
        candidates = {id(v): v for v in values if all(hasattr(v, field) for field in required)}
        if len(candidates) != 1:
            raise ValueError('无法唯一绑定请求对象及其实际身份字段')
        return next(iter(candidates.values()))
    return read
