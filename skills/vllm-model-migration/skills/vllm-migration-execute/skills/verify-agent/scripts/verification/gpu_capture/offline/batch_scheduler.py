"""按调用方登记的请求身份广播物理批次；只封存引擎实际交付的输出。"""
from collections import Counter
import json
import os
from pathlib import Path
from uuid import uuid4

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from ..record import write_json


class BatchSchedule:
    def schedule(self):
        output = super().schedule()
        if not output.num_scheduled_tokens:
            return output
        path = Path(os.environ['VLLM_GPU_COLLECTION_ACTIVE'])
        active = json.loads(path.read_bytes())
        if getattr(self, '_batch_attempt', None) != active['trace_id']:
            self._batch_attempt = active['trace_id']
            self._batch_steps = Counter()
            self._accepted = Counter()
        forward = uuid4().hex
        packet = {}
        for internal, count in output.num_scheduled_tokens.items():
            request = self.requests[internal]
            key = self.member_key(active, request)
            packet[internal] = {'trace_id': key, 'internal_id': internal, 'count': count,
                                'forward_id': forward, 'forward_index': self._batch_steps[key]}
            self._batch_steps[key] += 1
        output.gpu_batch = packet
        return output

    def member_key(self, active, request):
        key = request.trace_headers['precision-member']
        if key not in active['members']:
            raise ValueError('GPU 调度出现未登记的请求')
        return key

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        packet = getattr(scheduler_output, 'gpu_batch', {})
        for client in result.values():
            for item in client.outputs:
                if item.request_id in packet and item.new_token_ids:
                    step = packet[item.request_id]
                    key = step['trace_id']
                    token, = item.new_token_ids
                    index = self._accepted[key]
                    dest = Path(os.environ['VLLM_GPU_COLLECTION_ACTIVE']).parent / key / f'accepted-{index}.json'
                    write_json(dest, {**step, 'output_index': index, 'token_id': token})
                    self._accepted[key] += 1
        return result


class SyncBatchScheduler(BatchSchedule, Scheduler):
    pass


class AsyncBatchScheduler(BatchSchedule, AsyncScheduler):
    pass
