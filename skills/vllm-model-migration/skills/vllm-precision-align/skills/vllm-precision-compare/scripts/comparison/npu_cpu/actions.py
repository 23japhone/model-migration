"""L0 原模块 CPU 重放及 L1 原生 acc_check 的公开回执。"""
def compare(action, request, output):
    if action == 'module-cpu':
        from .l0 import run
        report = run(request.value, request.ref)
    else:
        from .api import run
        output.parent.mkdir(parents=True, exist_ok=True)
        report = run(request.value, request.ref, output.parent)
    return {**report, 'task_id': 'vllm-precision-compare', 'operation': action, 'status': 'completed',
            'evidence': {**report.get('evidence', {}), 'request': request.ref}}
