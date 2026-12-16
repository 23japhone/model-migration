"""仅在指定文本前向打开 msProbe，并在 execute_model 返回后恢复普通采集器。"""
import os
from time import monotonic

from .gate import TargetGate
from .manifest import runtime_versions
from .plan import is_target, read_plan
from .. import state
from ..parallel import request_folder


def check_observer(owned):
    from msprobe.core.common.runtime import Runtime
    from msprobe.pytorch import PrecisionDebugger
    if PrecisionDebugger._instance is not owned or Runtime.is_running:
        raise ValueError('定向采集要求独占静止的 msProbe 实例')
    if owned is not None and owned.service.config.async_dump is not False:
        raise ValueError('定向 msProbe 采集器要求同步落盘')


def can_arm():
    try:
        check_observer(None)
    except (AttributeError, ImportError, ValueError):
        return False
    return True


def start(rec):
    frame = rec.frame
    folder = request_folder(rec.folder)
    intent = state.read(folder / 'intent.json')
    digest = intent['tensor_plan']['sha256']
    if getattr(rec, 'target_plan_key', None) != (rec.folder, digest):
        _, rec.target_plan = read_plan(folder / 'tensor-plan.json', digest)
        versions = runtime_versions()
        expected = rec.target_plan.get('runtime_versions', {}).get('npu')
        if not versions_match(rec.target_plan, expected, versions):
            raise ValueError('NPU 的实际软件版本与计划不同')
        rec.target_versions = versions
        rec.target_plan_key = rec.folder, digest
    check_observer(rec.debugger)
    request = rec.runner.requests[frame['internal_id']]
    if getattr(request, 'mm_features', None):
        raise ValueError('定向采集仅支持纯文本请求')
    if not select_target(rec, frame, request):
        return
    if 'topology' in rec.target_plan and rec.world_size == 1:
        worker = state.read(folder / 'target-worker.json')
        if worker['pid'] != os.getpid() or worker['rank'] != rec.rank:
            raise ValueError('定向计划绑定了另一个单卡 worker 进程')
        frame.update(rank=rec.rank, device=worker['device'])
    if (rec.folder / 'target-frame.json').exists():
        raise ValueError('同一请求多个前向命中指定位置')
    state.write(rec.folder / 'target-frame.json', {'forward_id': frame['forward_id'], 'plan_sha256': digest})
    debugger = rec.prepare_probe()
    check_observer(debugger)
    frame.update(targeted=True, versions=rec.target_versions)
    model = rec.runner.get_model()
    gate = capture_gate(rec, model)
    rec.capture_start = monotonic()
    rec.target_gate = gate
    collector = debugger.service.data_collector
    from contextlib import ExitStack
    from .module_boundaries import module_boundaries
    hooks = ExitStack()
    hooks.enter_context(gate.intercept(collector))
    rec.target_hooks = hooks
    try:
        debugger.start(model=model, rank_id=rec.rank)
        if debugger.service.data_collector is not collector or debugger.service.config.async_dump is not False:
            raise ValueError('msProbe 启动时变更了定向过滤采集器或同步写盘设置')
        hooks.enter_context(module_boundaries(collector, model, gate.errors))
        if getattr(gate, 'wrap_root', True) and getattr(gate, 'qwen', None):
            from ..decode_cache.snapshots import observer_only
            gate.qwen.wrap_root(hooks, gate, observer_only)
        frame['native_step'] = debugger.service.current_iter
    except Exception:
        # The runner records observer errors and continues inference. Disarm before it enters the model.
        close(rec)
        raise


def select_target(rec, frame, request):
    if rec.target_plan['format'] == 'qwen3-attention-replay-plan-v1':
        if frame['output_index'] >= rec.target_plan['position']:
            return False
        from ..attention_replay.watch import begin
        if rec.runner.vllm_config.cache_config.enable_prefix_caching:
            raise ValueError('定点验收需要关闭前缀复用，以观察本次请求全部真实写入')
        begin(rec)
    selected = target_forward(rec.target_plan, frame, request)
    if selected and rec.target_plan.get('w8a8_mode'):
        from ..diagnostic.w8a8 import check_runner
        check_runner(rec.runner)
    return selected


def versions_match(plan, expected, actual):
    if plan['format'] == 'qwen3-attention-replay-plan-v1':
        return bool(actual)
    if plan['format'] == 'npu-cpu-worker-plan-v1':
        return bool(expected) and all(actual.get(k) == v for k,v in expected.items())
    return expected == actual


def target_forward(plan, frame, request):
    prompt, output = request.prompt_token_ids, request.output_token_ids
    if 'batch_layout' in frame and frame['output_index'] == plan['position'] - 1:
        from ..batch.workload_trace import observed_prefix
        output = observed_prefix(frame, prompt)
    if plan['format'] == 'npu-cpu-worker-plan-v1':
        if frame['output_index'] != plan['position']-1:
            return False
        if list(prompt) != plan['prompt_token_ids'] or [*prompt,*output] != plan['prefix_token_ids']:
            return False
    return is_target(plan, frame, prompt, output)


def capture_gate(rec, model):
    if rec.target_plan['format'] == 'qwen3-attention-replay-plan-v1':
        from ..attention_replay.gate import AttentionGate
        return AttentionGate(rec, model)
    if rec.target_plan['format'] == 'npu-cpu-worker-plan-v1':
        from ..diagnostic.gate import ModuleGate
        return ModuleGate(rec.target_plan, rec.folder, rec.rank, model, coverage=rec.coverage, positions=rec.frame['positions'], batch=rec.frame if 'batch_layout' in rec.frame else None, architecture=getattr(rec, 'architecture', None))
    return TargetGate(rec.target_plan, rec.folder, rank=rec.rank if rec.world_size > 1 else None, model=model)


def close(rec):
    write_hooks = getattr(rec, 'attention_write_hooks', None)
    if write_hooks is not None:
        write_hooks.close()
        rec.attention_write_hooks = None
    hooks = getattr(rec, 'target_hooks', None)
    if hooks is None:
        return
    try:
        try:
            rec.debugger.stop()
        finally:
            rec.debugger.step()
    finally:
        hooks.__exit__(None, None, None)
        rec.target_hooks = None
        gate = rec.target_gate
        rec.frame.update(tensors=gate.rows, tensor_errors=gate.errors, capture_seconds=monotonic() - rec.capture_start)
        rec.target_gate = None


def requests_prediction(frame):
    return frame.get('profile') == 'token_prediction' or frame.get('targeted') is True
