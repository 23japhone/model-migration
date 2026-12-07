"""识别直接转发至 forward 的 Eager 分支，避免替换带有额外效果的调用。"""
import ast
import inspect
from textwrap import dedent


def direct_forward(method):
    try:
        tree = ast.parse(dedent(inspect.getsource(method.__code__)))
        function, = tree.body
        signature = function.args
        if not isinstance(function, ast.FunctionDef) or signature.kwonlyargs:
            return False
        receiver, = signature.posonlyargs + signature.args
        instance = receiver.arg
        args, kwargs = signature.vararg.arg, signature.kwarg.arg
    except (OSError, TypeError, SyntaxError, AttributeError, IndexError, ValueError):
        return False
    body = list(function.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body.pop(0)
    if body and isinstance(body[0], ast.If):
        condition = body[0].test
        if isinstance(condition, ast.BoolOp) and isinstance(condition.op, ast.Or):
            condition = condition.values[0]
        if ast.unparse(condition) != instance + '.do_not_compile':
            return False
        body = body[0].body
    return (len(body) == 1 and isinstance(body[0], ast.Return)
            and ast.unparse(body[0].value) == f'{instance}.forward(*{args}, **{kwargs})')
