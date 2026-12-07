"""把实际捕图调用或已编译分段中的量化算子关联到所属模型层。"""
# 仅接受已知语义的原生量化算子及 FX 的实际模块栈。其他融合实现保留未观测。
OPS = {'npu::npu_quant_matmul', 'npu::npu_weight_quant_batchmatmul',
       'aten::_scaled_mm', 'aten::_weight_int4pack_mm'}


def compiled_calls(owner, paths):
    module = getattr(owner, 'runnable', None)
    graph = getattr(module, 'graph', None)
    nodes = getattr(getattr(graph, 'graph', graph), 'nodes', ())
    outputs = [node for node in nodes if node.op == 'output']
    visited, calls = set(), set()
    while outputs:
        node = outputs.pop()
        if node in visited:
            continue
        visited.add(node)
        outputs.extend(node.all_input_nodes)
        op = getattr(getattr(node.target, '_schema', None), 'name', None)
        if node.op == 'call_function' and op in OPS:
            stack = node.meta.get('nn_module_stack', {})
            for entry in stack.values() if isinstance(stack, dict) else ():
                if not isinstance(entry, tuple) or len(entry) != 2 or not isinstance(entry[0], str):
                    continue
                source = entry[0]
                matches = [p for p in paths if source == p or source.removeprefix('L[\'self\'].') == p]
                calls.update(matches)
    return calls
