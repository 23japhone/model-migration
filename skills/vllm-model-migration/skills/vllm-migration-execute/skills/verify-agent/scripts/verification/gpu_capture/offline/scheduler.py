"""EngineCore 在同一份调度上标记所有 worker，记录更新之后真实接受的 Token。"""
import json
import os
from pathlib import Path
from uuid import uuid4

from vllm.v1.core.sched.scheduler import Scheduler

from ..record import write_json


class CaptureScheduler(Scheduler):
    def schedule(self):
        output = super().schedule()
        if output.num_scheduled_tokens:
            internal, = output.num_scheduled_tokens
            active = json.loads(Path(os.environ['VLLM_GPU_COLLECTION_ACTIVE']).read_bytes())
            if getattr(self, '_capture_trace', None) != active['trace_id']:
                self._capture_trace = active['trace_id']
                self._capture_index = 0
            output.gpu_collection = {'trace_id':active['trace_id'], 'forward_id':uuid4().hex,
                                     'forward_index':self._capture_index, 'internal_id':internal, 'output_index':self.requests[internal].num_output_tokens}
            self._capture_index += 1
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        packet = getattr(scheduler_output, 'gpu_collection', None)
        if packet:
            active = json.loads(Path(os.environ['VLLM_GPU_COLLECTION_ACTIVE']).read_bytes())
            if active['trace_id'] != packet['trace_id']:
                raise ValueError('GPU 调度结果与当前采集请求不同')
            for client in result.values():
                for row in client.outputs:
                    if row.request_id == packet['internal_id'] and row.new_token_ids:
                        token, = row.new_token_ids
                        dest = Path(active['folder']) / f"accepted-{packet['output_index']}.json"
                        write_json(dest, {**packet, 'token_id':token})
        return result
