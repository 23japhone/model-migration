"""以原计分请求的实际到达条件驱动陪跑请求，并逐前向核验成员归属。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from threading import BoundedSemaphore, Lock
from time import monotonic_ns, sleep
from urllib.request import Request, urlopen

from ..evidence import bound, write
from .capture import invoke


def component(rows, target):
    by_id = {row['internal_id']: row for row in rows if 'internal_id' in row}
    found, pending = {}, [target['internal_id']]
    while pending:
        key = pending.pop()
        if key in found:
            continue
        row = by_id.get(key)
        if not row or row.get('errors') or not row.get('request'):
            raise ValueError('原批次缺少同伴请求或实测前向')
        trace = bound(row['trace'])
        found[key] = row
        pending.extend(member for step in trace['forwards'] for member in step['members'] if member not in found)
    return sorted(found.values(), key=lambda row: row['arrival_ns'])


def signature(trace, names, stop=None):
    result = []
    for step in trace['forwards']:
        members = [(names[r['internal_id']], r['token_range'], r['input_ids'], r['positions'], r['logits_index'])
                   for r in step['rows']]
        pending = bool(step.get('submission', {}).get('previous_pending'))
        result.append((members, step['phase'], step['output_index'], pending))
        if stop is not None and step['output_index'] == stop:
            return result
    if stop is not None:
        raise ValueError('批次时间线未覆盖目标接受位置')
    return result


class WorkloadChanged(ValueError):
    """目标步的实测批次没有复现。"""


class Replay:
    def __init__(self, task, index, timeout):
        source = bound(task['original_batch'])
        candidates = [r for r in source['requests'] if r.get('scored_response') and r.get('sample_id') == index
                      and r.get('subset') == task['subset']]
        if len(candidates) != 1 or not candidates[0].get('internal_id'):
            raise ValueError('正式评分未唯一绑定可重放批次')
        self.target, = candidates
        if self.target.get('errors'):
            raise ValueError('目标计分响应的原批次轨迹不完整')
        self.original = bound(self.target['trace'])
        self.rows = component(source['requests'], self.target)
        self.endpoint = task['endpoint'].rstrip('/')
        self.timeout = timeout
        self.pool = ThreadPoolExecutor(max_workers=self.original['policy']['max_in_flight'])
        self.futures = {}
        self.lock = Lock()
        self.capacity = BoundedSemaphore(self.original['policy']['max_in_flight'])
        self.target_active = False
        self.started = None

    def wait_arrival(self, row):
        delay = self.started + row['arrival_ns'] - self.rows[0]['arrival_ns'] - monotonic_ns()
        if delay > 0:
            sleep(delay / 1e9)

    def companion(self, row):
        body = json.dumps(bound(row['request']), ensure_ascii=False).encode()
        if row['route'] not in ('/v1/chat/completions', '/v1/completions'):
            raise ValueError('陪跑请求路由无效')
        self.wait_arrival(row)
        req = Request(self.endpoint + row['route'], data=body, headers={'Content-Type': 'application/json'})
        with self.capacity, urlopen(req, timeout=self.timeout) as response:
            return json.load(response)['id']

    def admit(self):
        with self.lock:
            if self.started is not None:
                raise ValueError('同一重放 attempt 收到了多个目标请求')
            self.started = monotonic_ns()
            for row in self.rows:
                if row is not self.target:
                    self.futures[row['internal_id']] = self.pool.submit(self.companion, row)
        self.wait_arrival(self.target)
        self.capacity.acquire()
        self.target_active = True

    def verify(self, folder, deployment, response_id, selected):
        try:
            self.compare(folder, deployment, response_id, selected)
        except WorkloadChanged:
            raise
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            write(folder / 'batch-replay.json', {'source': self.target['trace'], 'status':'insufficient_evidence', 'reason':str(error)})
            if 'tensor_plan' in selected:
                raise WorkloadChanged('目标现场缺少可核验的批次轨迹') from error

    def compare(self, folder, deployment, response_id, selected):
        responses = {key: future.result() for key, future in self.futures.items()}
        target = self.target['internal_id']
        responses[target] = response_id
        current, refs = {}, {}
        for key, response in responses.items():
            query = {'operation': 'batch-trace', 'source': deployment, 'response_id': response}
            refs[key] = invoke(folder, query)['batch_trace']
            current[key] = bound(refs[key])
            if current[key]['errors'] or current[key]['response_id'] != response or current[key]['deployment'] != deployment:
                raise ValueError('重放批次缺少完整的成员轨迹')
        matches = self.matches(current, target, selected)
        write(folder / 'batch-replay.json', {'source': self.target['trace'], 'target_trace': refs[target],
              'members': refs, 'shared': current[target]['shared'], 'overlap': current[target]['overlap'],
              'membership_changed': bool(current[target]['membership_changes']),
              'status': 'reproduced' if matches else 'not_reproduced'})
        if not matches and 'tensor_plan' in selected:
            raise WorkloadChanged('not_reproduced：目标步之前的混批成员或数值输入已变化')

    def matches(self, current, target, selected):
        names = {r['internal_id']: r['internal_id'] for r in self.rows}
        replayed = {trace['internal_id']: old for old, trace in current.items()}
        stop = bound(selected['tensor_plan'])['position'] - 1 if 'tensor_plan' in selected else None
        try:
            expected = signature(self.original, names, stop)
            if self.original['policy'] != current[target]['policy'] or expected != signature(current[target], replayed, stop):
                return False
            if 'prediction_batch' in selected:
                return same_prediction_workload(selected['prediction_batch'], self.target['trace'], expected, stop)
            return True
        except (KeyError, ValueError):
            return False


def same_prediction_workload(reference, original, expected, stop):
    second = bound(reference)
    if second['source'] != original or not second.get('target_trace'):
        return False
    previous = bound(second['target_trace'])
    names = {bound(ref)['internal_id']: old for old, ref in second['members'].items()}
    return signature(previous, names, stop) == expected


@contextmanager
def replay(task, index, timeout):
    if 'original_batch' not in task:
        yield None
        return
    group = Replay(task, index, timeout)
    try:
        yield group
    finally:
        if group.target_active:
            group.capacity.release()
        group.pool.shutdown(wait=True, cancel_futures=False)
