"""在 vLLM 服务暖机后安装与离线采集相同的 CUDA worker 探针。"""
import json
import os
from pathlib import Path

from vllm.v1.request import Request
from vllm.v1.worker.gpu_worker import Worker

from ..offline.extension import CaptureExtension
from ..offline.scheduler import CaptureScheduler
from ..record import write_json


class HttpWorker(Worker, CaptureExtension):
    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        options = json.loads(Path(os.environ['GRAPH_HTTP_OPTIONS']).read_bytes())
        ready = self.gpu_capture_arm(options)
        write_json(Path(options['folder']) / f"ready-{ready['rank']}.json", ready)
        return result


class ExternalIdentity:
    def __init__(self, *args, **kwargs):
        # 0.20.2 的 Request 构造器丢弃 EngineCoreRequest.external_req_id。
        original = Request.from_engine_core_request

        def build(cls, request, block_hasher):
            result = original(request, block_hasher)
            result.graph_http_external_id = request.external_req_id
            return result

        Request.from_engine_core_request = classmethod(build)
        super().__init__(*args, **kwargs)

class HttpScheduler(ExternalIdentity, CaptureScheduler):
    def schedule(self):
        output = super().schedule()
        packet = getattr(output, 'gpu_collection', None)
        if packet and packet['forward_index'] == 0:
            req = self.requests[packet['internal_id']]
            dest = Path(os.environ['GRAPH_HTTP_OPTIONS']).with_name('scheduler.json')
            write_json(dest, {'internal_id':req.request_id, 'external_id':req.graph_http_external_id,
                              'prompt_ids':list(req.prompt_token_ids), 'params':str(req.sampling_params)})
        return output


from ..offline.batch_scheduler import AsyncBatchScheduler, SyncBatchScheduler


class HttpMember(ExternalIdentity):
    def member_key(self, active, request):
        from hashlib import sha256
        external = request.graph_http_external_id
        key = sha256(external.encode()).hexdigest()
        if not self._batch_steps[key]:
            folder = Path(active['folder']) / key
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / 'scheduler.json', {'internal_id': request.request_id, 'external_id': external,
                       'prompt_ids': list(request.prompt_token_ids)})
        return key


class SyncHttpBatch(HttpMember, SyncBatchScheduler):
    pass


class AsyncHttpBatch(HttpMember, AsyncBatchScheduler):
    pass
