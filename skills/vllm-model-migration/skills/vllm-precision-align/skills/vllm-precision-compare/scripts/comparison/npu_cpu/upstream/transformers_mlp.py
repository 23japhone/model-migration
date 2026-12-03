"""按现场配置发现 meta 模型中的门控 MLP，验证计算边界后绑定本次权重。"""
import operator

from .providers import provenance


def skeleton(config, torch):
    from transformers import AutoConfig, AutoModelForCausalLM
    fields = dict(config)
    cfg = AutoConfig.for_model(fields.pop('model_type'), **fields)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation='eager', trust_remote_code=False)
    return model.eval()


def verified_activation(activation, torch):
    if type(activation) is torch.nn.SiLU:
        return not activation.inplace
    nodes = list(torch.fx.symbolic_trace(activation).graph.nodes)
    if len(nodes) != 3:
        return False
    arg, op, output = nodes
    return (arg.op == 'placeholder' and op.op == 'call_function' and op.target is torch.nn.functional.silu
            and op.args == (arg,) and op.kwargs.get('inplace', False) is False and output.args == (op,))


def verify_graph(module, torch):
    if not verified_activation(module.act_fn, torch):
        raise ValueError('上游激活未绑定到 SiLU')
    class Trace(torch.fx.Tracer):
        def is_leaf_module(self, child, path):
            return child is module.act_fn or super().is_leaf_module(child, path)

    nodes = list(Trace().trace(module).nodes)
    if len(nodes) != 7:
        raise ValueError('上游 MLP 的计算边界与合并门控投影不同')
    roles = {n.target: n for n in nodes if n.op == 'call_module'}
    gate, up, down = (roles[k] for k in ('gate_proj', 'up_proj', 'down_proj'))
    if any(type(module.get_submodule(n.target)) is not torch.nn.Linear for n in (gate, up, down)):
        raise ValueError('上游投影不是原生 Linear')
    check_connections(nodes, roles, torch)


def check_connections(nodes, roles, torch):
    gate, up, down = (roles[k] for k in ('gate_proj', 'up_proj', 'down_proj'))
    arg, output = nodes[0], nodes[-1]
    act, mul = roles['act_fn'], down.args[0]
    if arg.op != 'placeholder' or output.op != 'output' or any(n.kwargs for n in nodes):
        raise ValueError('上游 forward 的输入或输出接口不同')
    if mul.op != 'call_function' or mul.target not in (operator.mul, torch.mul):
        raise ValueError('上游门控不使用逐元素乘法')
    expected = ((arg,), (arg,), (gate,), (act, up), (mul,), (down,))
    if (gate.args, up.args, act.args, mul.args, down.args, output.args) != expected:
        raise ValueError('上游 forward 的投影、门控或输出连接与现场不同')


def promote_gate(module, args):
    return (args[0].float(),)


def round_before_down(module, args):
    return (args[0].to(module.weight.dtype),)


def discover(model, path, torch):
    module = model.get_submodule(path)
    verify_graph(module, torch)
    if set(module.state_dict()) != {'gate_proj.weight', 'up_proj.weight', 'down_proj.weight'}:
        raise ValueError('上游门控 MLP 权重集合不同')
    info = provenance('transformers', type(module))
    module.act_fn.register_forward_pre_hook(promote_gate)
    module.down_proj.register_forward_pre_hook(round_before_down)
    return module, info


def execute(module, torch, weights, x):
    packed, down = weights
    gate, up = packed.chunk(2, dim=0)
    state = {'gate_proj.weight': gate, 'up_proj.weight': up, 'down_proj.weight': down}
    for name, target in module.named_parameters():
        if target.shape != state[name].shape:
            raise ValueError('上游投影权重形状与现场不同 ' + name)
    return torch.func.functional_call(module, state, (x,), strict=True)
