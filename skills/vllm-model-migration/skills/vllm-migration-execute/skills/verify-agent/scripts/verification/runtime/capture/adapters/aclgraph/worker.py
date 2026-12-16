"""单卡图 runner 与现有请求/采样协议之间的连接。"""
from contextlib import contextmanager
from hashlib import sha256
import sys
from time import perf_counter

from .. import state, parallel
from ..architecture import discover
from ..worker import Recorder
from . import hooks, prediction
from .replay import ReplayLog, active


class GraphRecorder(Recorder):
    def __init__(self, runner):
        self.runner = runner
        self.folder = self.frame = self.pending = None
        self.options = state.read(state.root() / 'graph.json')
        self.mode = runner.compilation_config.cudagraph_mode.name
        identity = parallel.worker_group(runner)
        self.rank = identity['rank']
        self.world_size = identity.get('world_size', 1)
        self.pending_vectors = {}
        self.diagnostic = None
        from ..batch.workload import worker_policy
        workload = worker_policy(runner)
        if ((runner.use_async_scheduling and not workload) or runner.speculative_config or not runner.use_aclgraph
                or self.mode != self.options['requested_mode']):
            raise ValueError('ACLGraph runner 实际模式或同步调度与申请不符')
        self.native = getattr(runner, 'debugger', None)
        self.dump_armed = False
        if self.options['native'] != (self.native is not None):
            raise ValueError('实际原生图 debugger 与配置不匹配')
        self.log = ReplayLog(self.mode)
        self.size = runner.model_config.get_vocab_size()
        model = runner.get_model()
        self.architecture = discover(model, runner.model_config.hf_text_config)
        if not self.rank:
            self.install_sampler(include_random=False)
        if self.options.get('graph_diagnostic'):
            from .diagnostic import GraphDiagnostic
            self.diagnostic = GraphDiagnostic(model, self.architecture, self.rank,
                max_bytes=self.options.get('graph_diagnostic_bytes', 512 * 1024**2),
                tp_size=self.world_size,
                capture_w8a8=(self.world_size in (1, 2, 4, 8) and getattr(runner.model_config,'quantization',None) == 'compressed-tensors'),
                capture_sizes=runner.compilation_config.cudagraph_capture_sizes)
        self.observer = None
        capability = {}
        if self.options['observe_cache']:
            from .observations import GraphObservations
            path = state.root() / 'decode-cache.json'
            self.observer = GraphObservations(model, self.architecture, state.read(path))
            capability = {'decode_cache': {'status': 'ready', 'full_request': True,
                          'config_sha256': sha256(path.read_bytes()).hexdigest()}}
        hooks.recorder = self
        role = 'worker' if self.world_size == 1 else f'worker-rank{self.rank}'
        state.ready(role, mode='aclgraph', graph=self.options, **identity, **workload, synchronous=not runner.use_async_scheduling, vocab_size=self.size,
                    graph_diagnostic=self.diagnostic is not None, tensor_alignment=self.diagnostic is not None,
                    use_async_scheduling=runner.use_async_scheduling, token_prediction=True,
                    architecture=self.architecture, layers=[r['path'] for r in self.architecture['layers']],
                    coverage_capability='graph_replay', **capability)

    def candidate(self, result):
        if not self.frame.get('trace_only'):
            super().candidate(result)

    def scores(self, logits):
        if self.frame.get('trace_only'):
            return
        if not self.runner.input_batch.sampling_metadata.all_greedy:
            raise ValueError('图模式采集需要实际 greedy 采样')
        if self.native or prediction.needs_vectors(self.frame):
            super().scores(logits)

    def disarm(self):
        if self.dump_armed:
            self.native.switch.fill_(0)
            self.dump_armed = False

    def select(self, schedule):
        self.disarm()
        self.frame = self.pending = None
        self.pending_vectors = {}
        self.frame = prediction.choose(self, schedule)
        if not self.frame:
            return
        self.frame.update(started_monotonic=perf_counter(), errors=[], graph_mode=self.mode)
        self.measure = prediction.measure_window(self)
        if self.step and self.step['forward_id'] != self.frame['forward_id']:
            raise ValueError('目标采集窗口与实际图调度的前向 ID 不一致')
        if self.native and self.measure:
            self.frame['native_step'] = self.native.step_id
            self.frame['native_rank'] = self.native._rank_dir_name()
            self.native.switch.fill_(1)
            self.dump_armed = True
        self.timings = []
        self.log.start()
        if self.observer and self.measure:
            self.observer.start(self.folder, self.frame)

    def start(self, ids, positions):
        if 'batch_layout' not in self.frame and list(self.runner.input_batch.req_ids) != [self.frame['internal_id']]:
            raise ValueError('图 worker 实际批内请求不符')
        self.frame['batch_ids'] = list(self.runner.input_batch.req_ids)
        if self.frame.get('trace_only'):
            return
        self.input_metadata(ids, positions)
        if self.frame.get('profile') == 'tensor_alignment':
            prediction.start_diagnostic(self)
        state.write(self.folder / ('begin-' + self.frame['forward_id'] + '.json'), self.frame)

    def bind_inputs(self, binding, args, kwargs):
        if self.observer:
            from mindie_debugger.aclgraph import ACLGraphAddressTracker
            tracker = ACLGraphAddressTracker()
            binding['addresses'] = tracker.bind_capture_inputs(args=args, kwargs=kwargs)
            binding['tracker'] = tracker

    def verify_inputs(self, graph, args, kwargs):
        if not self.observer or active.get() is not self or not self.measure:
            return
        item = self.log.graphs.get(graph)
        if item:
            from mindie_debugger.aclgraph import ACLGraphAddressTracker
            binding = item['binding']
            current = ACLGraphAddressTracker().bind_capture_inputs(args=args, kwargs=kwargs)
            if current.keys() != binding['addresses'].keys():
                self.frame['errors'].append('图静态输入张量集合变化')
            report = binding['tracker'].verify_replay_inputs(args=args, kwargs=kwargs)
            self.frame.setdefault('address_checks', []).append({
                'graph_id': item['graph_id'], 'next_ordinal': item['ordinal']+1,
                'checked_inputs': list(current), 'status': report['status']})
            if report['violation_count']:
                self.frame['errors'].append(str(report['first_violation']))

    def captured(self, item, elapsed):
        record = {k: v for k, v in item.items() if k != 'binding'}
        record.update(capture_seconds=elapsed, static_inputs=item['binding'].get('addresses', {}))
        state.write(state.root() / ('graph-' + item['graph_id'] + '.json'), record)

    @staticmethod
    def start_clock():
        import torch
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        return start, end

    def collect_times(self):
        for event, start, end in self.timings:
            end.synchronize()
            event['device_seconds'] = start.elapsed_time(end) / 1000

    def completed_graph(self, graph, elapsed, timing):
        item = self.log.graphs[graph]
        event = self.log.events[-1]
        event['enqueue_seconds'] = elapsed
        if timing is not None:
            start, end = timing
            self.observe(end.record)
            self.timings.append((event, start, end))
        if self.observer and self.measure:
            self.observer.replayed(item)
        if self.diagnostic and self.frame.get('targeted'):
            self.diagnostic.replayed(item)

    @contextmanager
    def observing(self, padded):
        from vllm.forward_context import get_forward_context
        self.frame['graph_mode'] = get_forward_context().cudagraph_runtime_mode.name
        token = active.set(self)
        self.frame['padded_tokens'] = padded
        self.frame['mamba_mode'] = getattr(self.runner.cache_config, 'mamba_cache_mode', 'none')
        start = perf_counter()
        try:
            with prediction.scope(self):
                yield
        finally:
            active.reset(token)
            self.frame['forward_seconds'] = perf_counter() - start

    def close(self):
        if sys.exc_info()[0] is not None:
            self.disarm()
            return
        if self.measure:
            import torch
            self.frame['peak_npu_allocated_bytes'] = torch.npu.max_memory_allocated(self.runner.device)
            self.observe(self.collect_times)
        result = self.log.finish()
        self.frame['replays'] = result['replays']
        self.frame['replay_errors'] = result['errors']
        self.frame['errors'].extend(result['errors'])
        prediction.publish_replays(self)
        if self.observer and self.measure:
            self.observer.finish()
        if self.diagnostic and self.frame.get('targeted'):
            self.diagnostic.finish()

    def logits(self):
        if self.frame.get('trace_only'):
            self.pending = self.runner.execute_model_state
        elif self.native or prediction.needs_vectors(self.frame):
            super().logits()
        else:
            self.pending = self.runner.execute_model_state

    def finish(self, result):
        if self.frame.get('trace_only'):
            return
        if self.dump_armed and self.native.step_id != self.frame['native_step'] + 1:
            self.frame['errors'].append('msProbe 归档步号没有对应这一次前向')
        self.frame['finished_monotonic'] = perf_counter()
        super().finish(result)
