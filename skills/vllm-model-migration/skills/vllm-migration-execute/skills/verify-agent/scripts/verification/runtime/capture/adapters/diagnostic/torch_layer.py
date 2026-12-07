"""发现可从简单构造属性及状态完整重建的原生 PyTorch 叶模块。"""
import ast
from functools import lru_cache
import hashlib
import inspect
import textwrap


@lru_cache(maxsize=256)
def forward_schema(cls):
    source = textwrap.dedent(inspect.getsource(cls.forward))
    function = ast.parse(source).body[0]
    body = [s for s in function.body if not isinstance(s, ast.Expr) or not isinstance(s.value, ast.Constant)]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return None
    call = body[0].value
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
        return None
    if not isinstance(call.func.value, ast.Name) or call.func.value.id not in ('F', 'torch'):
        return None
    values = [*call.args, *(k.value for k in call.keywords)]
    fields = set()
    for value in values:
        if isinstance(value, (ast.Name, ast.Constant)):
            continue
        if not isinstance(value, ast.Attribute) or ast.unparse(value.value) != 'self':
            return None
        fields.add(value.attr)
    return fields, hashlib.sha256(source.encode()).hexdigest()


def describe(module, torch):
    cls = type(module)
    if module.training or module._modules or getattr(torch.nn, cls.__name__, None) is not cls:
        return None
    if not cls.__module__.startswith('torch.nn.modules.'):
        return None
    try:
        schema = forward_schema(cls)
        if schema is None:
            return None
        fields, digest = schema
        attrs = constructor(module)
        available = attrs.keys() | module._parameters.keys() | module._buffers.keys()
        if not fields <= available:
            raise ValueError('原生 forward 依赖未封存的属性')
        return {'kind': 'torch.nn.discovered', 'class': cls.__name__, 'constructor': attrs,
                'forward_sha256': digest, 'version': str(torch.__version__)}
    except (OSError, TypeError, SyntaxError):
        return None


def constructor(module):
    attrs = {}
    for name, param in inspect.signature(type(module)).parameters.items():
        if name in ('dtype', 'device'):
            continue
        if param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            raise ValueError('无法绑定原生构造参数 ' + name)
        value = getattr(module, name)
        if value is not None and type(value) not in (int, bool, str, float):
            raise ValueError('无法保真编码原生构造属性 ' + name)
        attrs[name] = value
    return attrs
