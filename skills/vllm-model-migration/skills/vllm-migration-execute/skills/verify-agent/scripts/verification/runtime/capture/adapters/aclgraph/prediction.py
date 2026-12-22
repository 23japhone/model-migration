"""从 worker 的真实前向连接图回放、采样和定点诊断。"""
from contextlib import nullcontext
import os

from .. import parallel, state
from ..alignment import worker as targeted
from ..alignment.manifest import runtime_versions
from ..alignment.plan import read_plan
from .trace_events import location


def scope(rec, *, capture=False):
    diagnostic = getattr(rec, 'diagnostic', None)
    active = capture or bool(rec.frame and rec.frame.get('targeted'))
    return diagnostic.dispatch() if diagnostic and active else nullcontext()


def start_diagnostic(rec):
    folder = parallel.request_folder(rec.folder)
    intent = state.read(folder / 'intent.json')
    digest = intent['tensor_plan']['sha256']
    _, plan = read_plan(folder / 'tensor-plan.json', digest)
    versions = runtime_versions()
    expected = plan.get('runtime_versions', {}).get('npu')
    if not rec.diagnostic or plan['format'] != 'npu-cpu-worker-plan-v1':
        raise ValueError('图 worker 未准备请求的诊断协议')
    if not targeted.versions_match(plan, expected, versions):
        raise ValueError('实际图运行版本与诊断计划不同')
    request = rec.runner.requests[rec.frame['internal_id']]
    if not targeted.target_forward(plan, rec.frame, request):
        return
    rec.frame.update(targeted=True, versions=versions)
    state.publish(rec.folder / 'target-frame.json', {'forward_id':rec.frame['forward_id'], 'plan_sha256':digest})
    rec.diagnostic.start(rec.folder, rec.frame, plan)


def choose(rec, schedule):
    rec.step = getattr(schedule, '_verify_graph_step', None)
    folder, internal = state.mapped()
    if internal not in schedule.num_scheduled_tokens:
        if rec.step is None:
            return None
        rec.folder = location(state.root(), 'requests', rec.step['internal_id'])
        return {**rec.step, 'trace_only':True, 'rank':rec.rank}
    rec.folder = folder
    identity = schedule._verify_forward
    if schedule.num_scheduled_tokens[internal] != identity['count'] or identity['internal_id'] != internal or (
            len(schedule.num_scheduled_tokens) > 1 and not getattr(schedule, '_verify_workload_steps', None)):
        raise ValueError('图前向混入其他调度成员')
    frame = parallel.select_frame(rec, schedule, internal) if rec.world_size > 1 else {**identity,'rank':0}
    profile = state.read(folder / 'intent.json').get('profile')
    if profile:
        frame['profile'] = profile
    return frame


def publish_replays(rec):
    if rec.step is None:
        return
    frame = rec.frame
    if 'batch_layout' in frame:
        from ..batch.workload_trace import publish_graph
        return publish_graph(rec)
    folder = location(state.root(), 'requests', rec.step['internal_id'])
    record = {key:frame[key] for key in ('rank','graph_mode','padded_tokens','replays','replay_errors','batch_ids')}
    state.publish(folder / f"rank{rec.rank}-{rec.step['forward_id']}.json",
                  {**record, 'pid':os.getpid(), 'step':rec.step})


def needs_vectors(frame):
    return frame.get('profile') in ('token_prediction','tensor_alignment')


def measure_window(rec):
    return not rec.frame.get('trace_only') and not needs_vectors(rec.frame)
