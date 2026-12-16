"""通过 vLLM 的 collective_rpc 在每个已加载的 CUDA worker 安装和移除采集器。"""
from importlib import metadata

from ...runtime.capture.adapters.alignment.linear_inventory import Inventory
from ...runtime.capture.adapters.alignment.manifest import runtime_versions
from ..graph.config import worker_mode
from ..runtime import verify_weights
from .worker import Recording
from .request import file_backed_loader
from .w8a8 import profile


def cuda_uuid(device):
    import torch
    return str(torch.cuda.get_device_properties(device).uuid).lower().removeprefix('gpu-')


def worker_rank(runner, options):
    from vllm.distributed import get_tp_group
    group = get_tp_group()
    parallel = runner.vllm_config.parallel_config
    sizes = [getattr(parallel,k,1) for k in ('data_parallel_size','pipeline_parallel_size',
             'prefill_context_parallel_size','decode_context_parallel_size','nnodes','nnodes_within_dp')]
    world = len(options['devices'])
    if any(n != 1 for n in sizes) or parallel.enable_expert_parallel:
        raise ValueError('GPU 仅支持单机纯 TP')
    if group.world_size != world or parallel.tensor_parallel_size != world:
        raise ValueError('GPU 实际 TP 数目与请求不同')
    rank = group.rank_in_group
    worker_mode(runner, options)
    batch = options.get('continuous_batching', {})
    if batch and (runner.vllm_config.scheduler_config.max_num_seqs < batch['max_in_flight'] or runner.vllm_config.cache_config.enable_prefix_caching):
        raise ValueError('GPU 可用批容量或前缀缓存与采集策略不符')
    if runner.device.type != 'cuda' or runner.use_async_scheduling is not (batch.get('scheduling_mode') == 'async') or runner.speculative_config:
        raise ValueError('GPU worker 设备、实际调度模式或推测解码与请求不符')
    if cuda_uuid(runner.device) != options['uuids'][rank]:
        raise ValueError('GPU worker 的实际 CUDA UUID 与此 rank 指定的物理设备不同')
    return rank


def gpu_engine(runner, plan, model_identity=None):
    file_backed_loader(runner.load_config.load_format)
    import torch
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    config = runner.model_config
    loader = type(get_model_loader(runner.load_config))
    if loader is not DefaultModelLoader:
        raise ValueError('实际模型权重加载器与已审核的 vLLM 文件加载器不同')
    actual = {'load_format':runner.load_config.load_format, 'loader':loader.__module__ + '.' + loader.__qualname__,
              'dtype':str(config.dtype), 'quantization':config.quantization, 'seed':config.seed,
              'vllm':metadata.version('vllm'), 'torch':str(torch.__version__), 'cuda':torch.version.cuda}
    if not config.enforce_eager:
        compilation = runner.vllm_config.compilation_config
        actual['attention_backends'] = sorted({group.backend.get_name() for groups in runner.attn_groups for group in groups})
        actual['compilation_config'] = {'cudagraph_mode':compilation.cudagraph_mode.name,
                                        'cudagraph_capture_sizes':list(compilation.cudagraph_capture_sizes)}
    w8a8 = profile(runner)
    if w8a8 is not None and (not plan or 'w8a8' in plan.get('gpu_engine', {})):
        actual['w8a8'] = {**w8a8, 'model_identity':model_identity}
    return actual


class CaptureExtension:
    def gpu_capture_arm(self, options):
        runner = self.model_runner
        rank = worker_rank(runner, options)
        actual = gpu_engine(runner, options.get('plan'), options['model_identity'])
        if getattr(self,'_gpu_recording',None):
            raise ValueError('GPU worker 已绑定另一次采集')
        if getattr(self,'_gpu_model_binding',None) != options['model_identity']:
            verify_weights(runner, options['model_identity'], options['model_files'])
            self._gpu_model_binding = options['model_identity']
        try:
            versions = runtime_versions()
        except metadata.PackageNotFoundError:
            versions = None
        if options.get('plan') and (not versions or versions != options['plan']['runtime_versions']['gpu']):
            raise ValueError('GPU 实际软件版本与张量计划不同或缺少 msProbe')
        if options.get('continuous_batching'):
            from .batch_worker import BatchRecording
            rec = BatchRecording(runner, options, rank)
        else:
            rec = Recording(runner, options, rank)
        if not rec.plan and versions and options.get('inventory',True):
            try:
                rec.inventory = Inventory(runner.get_model(),rank,len(options['devices']))
            except (ImportError, AttributeError, ValueError, TypeError, RuntimeError) as error:
                from ..record import write_json
                write_json(rec.folder/'inventory.json',{'calls':[], 'uncovered':['GPU 调用清单不可用：' + str(error)]})
        try:
            rec.install()
        except BaseException:
            rec.close()
            raise
        self._gpu_recording = rec
        return {'rank':rank,'versions':versions,'gpu_engine':actual,'uuid':cuda_uuid(runner.device)}

    def gpu_capture_disarm(self):
        rec = self._gpu_recording
        rec.close()
        self._gpu_recording = None
        if rec.inventory:
            from ..record import write_json
            write_json(rec.folder/'inventory.json',{'calls':rec.inventory.calls,'uncovered':rec.inventory.uncovered})
        return rec.rank

    def gpu_capture_cancel(self):
        rec = getattr(self, '_gpu_recording', None)
        if rec is not None:
            rec.close()
            self._gpu_recording = None
