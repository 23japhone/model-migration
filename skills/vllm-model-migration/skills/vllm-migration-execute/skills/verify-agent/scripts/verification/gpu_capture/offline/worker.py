"""vLLM 同步 GPU worker 的单请求观察器。每次前向身份由调度器广播。"""
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from ...runtime.capture.adapters.alignment.gate import TargetGate, replace
from ...runtime.capture.adapters.alignment.plan import is_target
from ..record import vector, write_json
from ..runtime import check_observer, initialize


def text_ids(runner, request, ids, embeddings, count):
    import torch
    if getattr(request, 'mm_features', None) or getattr(request, 'prompt_embeds', None) is not None:
        raise ValueError('GPU 定点采集仅支持由纯文本 Token 生成的请求')
    if embeddings is not None:
        # vLLM embeds text in _preprocess for multimodal-capable models, including text-only prompts.
        buffer = runner.inputs_embeds.gpu[:embeddings.shape[0]]
        if not embeddings.is_set_to(buffer) or embeddings.shape[0] < count:
            raise ValueError('GPU 模型输入没有绑定本次 runner 的文本 embedding 缓冲区')
        if ids is None:
            ids = runner.input_ids.gpu
    if ids is None or ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64) or ids.numel() < count:
        raise ValueError('GPU 模型前向缺少本次实际使用的整数 Token ID')
    return ids[:count].tolist()


def text_positions(positions, count):
    if positions is None or positions.ndim not in (1, 2) or positions.shape[-1] < count:
        raise ValueError('GPU 纯文本前向缺少有效位置轴')
    axes = positions[..., :count].reshape(-1, count).tolist()
    if not axes or any(axis != axes[0] for axis in axes):
        raise ValueError('GPU 文本前向的实际位置轴不一致')
    return axes[0]


class Recording:
    def __init__(self, runner, options, rank):
        self.runner = runner
        self.options = options
        self.rank = rank
        self.folder = Path(options['folder']) / f'rank-{rank}'
        self.folder.mkdir()
        self.plan = options.get('plan')
        self.hooks = ExitStack()
        self.frame = self.packet = None
        self.debugger = initialize(runner, self.folder) if self.plan else None
        self.inventory = None

    def install(self):
        for name, wrapper in (('execute_model', self.execute), ('_prepare_inputs', self.prepare),
                              ('_model_forward', self.forward), ('sample_tokens', self.sample)):
            replace(self.hooks, self.runner, name, wrapper(getattr(self.runner, name)))
        if self.rank == 0:
            sampler = self.runner.sampler
            replace(self.hooks, sampler, 'greedy_sample', self.greedy(sampler.greedy_sample))

    def close(self):
        self.hooks.close()

    def execute(self, original):
        def execute(scheduler_output, *args, **kwargs):
            self.frame = self.raw = self.probs = self.rows = None
            self.packet = getattr(scheduler_output, 'gpu_collection', None)
            if not scheduler_output.num_scheduled_tokens:
                return original(scheduler_output, *args, **kwargs)
            if not self.packet or self.packet['trace_id'] != self.options['trace_id']:
                raise ValueError('GPU worker 缺少本次调度器广播的前向身份')
            internal = self.packet['internal_id']
            if list(scheduler_output.num_scheduled_tokens) != [internal]:
                raise ValueError('GPU worker 收到非单请求调度')
            self.count = scheduler_output.num_scheduled_tokens[internal]
            start = monotonic()
            with ExitStack() as self.probe:
                result = original(scheduler_output, *args, **kwargs)
            if self.frame:
                self.frame['capture_seconds'] = monotonic() - start
                if self.rank == 0:
                    logits = self.runner.execute_model_state.logits
                    self.raw = self.full_row(logits).detach().to(device='cpu', copy=True)
            return result
        return execute

    def full_row(self, tensor):
        expected = self.runner.input_batch.vocab_size
        if tensor is None or tuple(tensor.shape) != (1, expected) or expected < 1:
            raise ValueError('GPU 输出 rank 缺少完整有效词表的唯一预测行')
        return tensor

    def prepare(self, original):
        def prepare(*args, **kwargs):
            result = original(*args, **kwargs)
            self.rows = result[0]
            return result
        return prepare

    def forward(self, original):
        def forward(input_ids=None, positions=None, **kwargs):
            self.frame = self.target(input_ids, positions, kwargs.get('inputs_embeds'))
            if self.options.get('graph_mode'):
                return self.graph_forward(original, input_ids, positions, kwargs)
            if self.frame and self.plan:
                self.open_probe()
            elif self.frame and self.inventory:
                try:
                    self.inventory.observe(self.probe)
                except (AttributeError, RuntimeError, ValueError, TypeError) as error:
                    self.inventory.uncovered.append('无法观察本次 GPU 前向：' + str(error))
            return original(input_ids=input_ids, positions=positions, **kwargs)
        return forward

    def graph_forward(self, original, ids, positions, kwargs):
        from vllm.compilation import cuda_graph
        from ..graph.replay import observe
        with observe(cuda_graph, self.options['graph_mode'],
                     preserve_score_on_fallback=self.options.get('preserve_score_on_fallback', False)) as evidence:
            result = original(input_ids=ids, positions=positions, **kwargs)
        self.physical_frame['graph_execution'] = evidence
        row = {**self.physical_frame, 'rank':self.rank, 'device':self.options['devices'][self.rank],
               'evidence_kind':'runtime'}
        write_json(self.folder / f"graph-{row['forward_index']}.json", row)
        return result

    def target(self, ids, positions, embeddings):
        internal = self.packet['internal_id']
        if list(self.runner.input_batch.req_ids) != [internal]:
            raise ValueError('GPU 实际输入批次与广播的请求不同')
        request = self.runner.requests[internal]
        actual_ids = text_ids(self.runner, request, ids, embeddings, self.count)
        prompt = list(request.prompt_token_ids)
        outputs = list(request.output_token_ids)
        if prompt != self.options['prompt_token_ids'] or len(outputs) != self.packet['output_index']:
            raise ValueError('GPU 实际请求前文或调度输出序号与冻结题目不同')
        frame = {**self.packet, 'input_ids': actual_ids, 'positions': text_positions(positions, self.count),
                 'logits_indices': self.rows.tolist()}
        self.physical_frame = frame
        scope = self.plan or {'prompt_token_ids':prompt, 'prefix_token_ids':prompt + outputs,
                              'position':len(outputs) + 1}
        return frame if is_target(scope, frame, prompt, outputs) else None

    def open_probe(self):
        check_observer(self.debugger)
        collector = self.debugger.service.data_collector
        rank = self.rank if len(self.options['devices']) > 1 else None
        self.gate = TargetGate(self.plan, self.folder, hardware='gpu', rank=rank, model=self.runner.get_model())
        self.probe.enter_context(self.gate.intercept(collector))
        self.probe.callback(self.debugger.step)
        self.probe.callback(self.debugger.stop)
        self.debugger.start(model=self.runner.get_model(), rank_id=self.rank)
        if self.debugger.service.data_collector is not collector or self.debugger.service.config.async_dump is not False:
            raise ValueError('GPU msProbe 启动时定向过滤器或同步状态改变')

    def greedy(self, original):
        def greedy(logits):
            result = original(logits)
            if self.frame:
                import torch
                if not self.runner.input_batch.sampling_metadata.all_greedy:
                    raise ValueError('GPU 实际采样须为单行贪心')
                scores = self.full_row(logits).detach().to(device='cpu', dtype=torch.float64)
                self.probs = torch.softmax(scores, dim=-1)
                self.candidate = int(result.item())
                if not torch.isfinite(self.raw).all() or not torch.isfinite(self.probs).all():
                    raise ValueError('GPU 原始 logits 或处理后概率含非有限数')
            return result
        return greedy

    def sample(self, original):
        def sample(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.frame:
                self.save(result)
                self.frame = None
            return result
        return sample

    def save(self, result):
        frame = self.frame
        if self.rank == 0:
            internal = frame['internal_id']
            ids = result.sampled_token_ids[result.req_id_to_index[internal]]
            if self.probs is None or list(ids) != [self.candidate]:
                raise ValueError('GPU 输出 rank 的实际采样 ID 与贪心候选不符')
            prefix = str(frame['output_index'])
            frame['prediction'] = {'token_id':self.candidate, 'raw_logits':vector(self.folder, prefix+'-raw', self.raw),
                                   'processed_probs':vector(self.folder, prefix+'-probs', self.probs)}
        frame.update(rank=self.rank, device=self.options['devices'][self.rank],
                     evidence_kind='runtime' if self.runner.device.type == 'cuda' else 'synthetic')
        if self.plan:
            frame.update(tensors=self.gate.rows, errors=self.gate.errors)
        write_json(self.folder / ('frame-' + str(frame['output_index']) + '.json'), frame)
