"""按 CUDA runner 的真实 packed 输入和选词行分发各成员的预测向量。"""
from contextlib import ExitStack, nullcontext
from pathlib import Path

from ...runtime.capture.adapters.alignment.gate import replace
from ..record import vector, write_json
from .worker import text_ids, text_positions


class BatchRecording:
    plan = inventory = None

    def __init__(self, runner, options, rank):
        self.runner, self.options, self.rank = runner, options, rank
        self.folder = Path(options['folder'])
        self.hooks = ExitStack()
        self.packet = self.sampling = None
        self.pending = {}

    def install(self):
        for name, wrapper in (('execute_model', self.execute), ('_prepare_inputs', self.prepare),
                              ('_model_forward', self.forward), ('sample_tokens', self.sample)):
            replace(self.hooks, self.runner, name, wrapper(getattr(self.runner, name)))
        if self.rank == 0:
            sampler = self.runner.sampler
            replace(self.hooks, sampler, 'greedy_sample', self.greedy(sampler.greedy_sample))

    def close(self):
        self.hooks.close()
        self.pending.clear()

    def execute(self, original):
        def execute(scheduler_output, *args, **kwargs):
            self.packet = getattr(scheduler_output, 'gpu_batch', None)
            self.frames = []
            try:
                result = original(scheduler_output, *args, **kwargs)
                pending = self.runner.execute_model_state
                if self.frames and self.rank == 0 and pending is not None:
                    self.pending[id(pending)] = (pending, self.frames, self.vectors(pending.logits))
                return result
            finally:
                self.packet = None
        return execute

    def prepare(self, original):
        def prepare(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.packet:
                self.indices = result[0].tolist()
            return result
        return prepare

    def layout(self, ids, positions, embeddings):
        runner, packet = self.runner, self.packet
        members = list(runner.input_batch.req_ids)
        if set(members) != set(packet) or len(members) != len(packet):
            raise ValueError('GPU 实际批内请求与调度不同')
        offsets = runner.query_start_loc.np[:len(members)+1].tolist()
        count = sum(p['count'] for p in packet.values())
        if not offsets or offsets[0] != 0 or offsets[-1] != count:
            raise ValueError('GPU worker 的 packed Token 边界与调度总数不同')
        if any(getattr(runner.requests[key], 'mm_features', None) or getattr(runner.requests[key], 'prompt_embeds', None) is not None for key in members):
            raise ValueError('GPU 混批采集要求全部成员为文本 Token 输入')
        tokens = text_ids(runner, runner.requests[members[0]], ids, embeddings, count)
        absolute = text_positions(positions, count)
        rows, start = [], 0
        for index, internal in enumerate(members):
            step = packet[internal]
            end = start + step['count']
            if offsets[index:index+2] != [start, end] or self.indices[index] != end - 1:
                raise ValueError('GPU 选词行不属于实际成员末行')
            rows.append({**step, 'batch_row': index, 'token_range': [start, end], 'input_ids': tokens[start:end],
                         'positions': absolute[start:end], 'logits_indices': [end - start - 1],
                         'packed_logits_index': self.indices[index], 'batch_num_tokens': count})
            start = end
        return rows

    def forward(self, original):
        def forward(input_ids=None, positions=None, **kwargs):
            if not self.packet:
                return original(input_ids=input_ids, positions=positions, **kwargs)
            rows = self.layout(input_ids, positions, kwargs.get('inputs_embeds'))
            window = nullcontext(None)
            if self.options.get('graph_mode'):
                from vllm.compilation import cuda_graph
                from ..graph.replay import observe
                window = observe(cuda_graph, self.options['graph_mode'], preserve_score_on_fallback=True)
            with window as graph:
                result = original(input_ids=input_ids, positions=positions, **kwargs)
            for row in rows:
                prefix_len = len(self.runner.requests[row['internal_id']].prompt_token_ids)
                frame = {**row, 'batch_members': [r['trace_id'] for r in rows], 'rank': self.rank,
                         'device': self.options['devices'][self.rank], 'output_index': max(0, row['positions'][-1]+1-prefix_len)}
                if graph is not None:
                    frame['graph_execution'] = graph
                self.frames.append(frame)
                directory = self.directory(frame)
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / ('forward-' + frame['forward_id'] + '.json'), frame)
                if graph is not None:
                    write_json(directory / f"graph-{frame['forward_index']}.json", frame)
            return result
        return forward

    def directory(self, frame):
        return self.folder / frame['trace_id'] / f'rank-{self.rank}'

    def vectors(self, logits):
        if tuple(logits.shape) != (len(self.frames), self.runner.model_config.get_vocab_size()):
            raise ValueError('GPU 全词表行数和布局不匹配')
        return logits.detach().to(device='cpu', copy=True)

    def sample(self, original):
        def sample(*args, **kwargs):
            pending = self.runner.execute_model_state
            self.sampling = self.pending.pop(id(pending), None)
            try:
                return original(*args, **kwargs)
            finally:
                self.sampling = None
        return sample

    def greedy(self, original):
        def greedy(logits):
            result = original(logits)
            if self.sampling:
                import torch
                pending, frames, raw = self.sampling
                if not self.runner.input_batch.sampling_metadata.all_greedy or logits.shape != raw.shape:
                    raise ValueError('GPU 实际 greedy 行与本次前向不符')
                probs = torch.softmax(logits.detach().to(device='cpu', dtype=torch.float64), dim=-1)
                candidates = result.tolist()
                for i, frame in enumerate(frames):
                    f, directory = frame['forward_id'], self.directory(frame)
                    data = {'token_id': int(candidates[i]), 'raw_logits': vector(directory, f+'-raw', raw[i:i+1]),
                            'processed_probs': vector(directory, f+'-probs', probs[i:i+1])}
                    write_json(directory / ('candidate-'+f+'.json'), data)
            return result
        return greedy
