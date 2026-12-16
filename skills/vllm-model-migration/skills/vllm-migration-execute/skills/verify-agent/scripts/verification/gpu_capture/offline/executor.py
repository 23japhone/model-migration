"""将 multiproc executor 实际选定的返回 rank 固定到本次采集回执。"""
import os
from pathlib import Path

from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from ..record import write_json


class CaptureExecutor(MultiprocExecutor):
    def execute_model(self, scheduler_output, *args, **kwargs):
        packet = getattr(scheduler_output, 'gpu_batch', None)
        result = super().execute_model(scheduler_output, *args, **kwargs)
        if packet:
            from .workload import observe_submission
            observe_submission(self, packet, result, Path(os.environ['VLLM_GPU_COLLECTION_ACTIVE']).parent)
        return result

    def _get_output_rank(self):
        rank = super()._get_output_rank()
        path = Path(os.environ['VLLM_GPU_COLLECTION_ACTIVE']).with_name('executor.json')
        write_json(path, {'output_rank':rank,'world_size':self.world_size})
        return rank
