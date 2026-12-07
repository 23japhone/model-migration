"""CPU-only files that use the same request, dispatch and graph identities as the workers."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
STAGE = ROOT / 'skills/vllm-migration-execute'
VERIFY = STAGE / 'skills/verify-agent'
sys.path[:0] = [str(ROOT/'scripts'), str(STAGE/'scripts'), str(VERIFY/'scripts')]
from migration_contracts.quantization import declaration
from verification.runtime.capture.adapters.aclgraph.trace_events import location


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False).encode()
    path.write_bytes(raw)
    return {'path':str(path), 'sha256':sha256(raw).hexdigest()}


class Sample:
    def __init__(self, root, size, mode):
        self.root, self.size, self.mode = root, size, mode
        root.mkdir(parents=True, exist_ok=True)
        self.info = declaration({'quantization_config':{'quant_method':'custom'}})
        self.declaration = put(root / 'quantization.json', self.info)
        self.workers = [self.worker(i) for i in range(size)]
        self.step = {'forward_id':uuid4().hex, 'internal_id':'engine-request', 'position':0,
                     'count':1, 'phase':'prefill', 'output_index':0}
        self.identifier = 'response-1'
        self.folder = location(root, 'requests', 'engine-request')
        self.case = self.response()
        self.graph = self.observations()

    def worker(self, rank):
        layer = {'status':'quantized', 'formats':{}, 'method':'demo.QuantMethod'}
        return {'rank':rank,'declaration_sha256':self.declaration['sha256'],'pid':rank+100,'host_pid':rank+200,'start_ticks':'400','namespace':'pid:[22]',
                'inventory':{'resolved':'custom','dtype':'float16','layers':{'linear':layer}}}

    def response(self):
        mapping = {'internal_id':'engine-request','external_id':'api-request','prompt_length':1}
        put(self.folder / 'identity.json', mapping)
        put(location(self.root, 'externals', 'api-request'), mapping)
        put(location(self.root, 'responses', self.identifier), {'response_id':self.identifier, 'complete':True,
            'calls':[{'external_id':'api-request','output_ids':[7]}]})
        put(self.folder / ('dispatch-'+self.step['forward_id']+'.json'), self.step)
        put(self.folder / 'accepted-0.json', {'forward_id':self.step['forward_id'], 'token_id':7})
        response = put(self.root / 'response.json', {'id':self.identifier})
        return {'id':'text', 'kind':'text', 'required':True, 'protocol':'pass', 'semantic':'pass',
                'response':{**response,'raw_path':response['path'],'raw_sha256':response['sha256']}}

    def frame_file(self, rank):
        return self.folder / f"quant-{rank}-{self.step['forward_id']}.json"

    def observations(self):
        ranks = []
        for worker in self.workers:
            rank = worker['rank']
            put(self.frame_file(rank), {'rank':rank,'pid':worker['pid'],'step':self.step,
                'calls':['linear'] if self.mode == 'eager' else []})
            events = []
            for n in range({'eager':0,'FULL':1,'PIECEWISE':2}[self.mode]):
                gid = uuid4().hex
                capture = put(self.root / ('graph-'+gid+'.json'), {'graph_id':gid, 'quant_rank':rank,
                    'quantized_calls':['linear'] if n == 0 else [], 'mode':self.mode})
                events.append({'graph_id':gid, 'capture':capture})
            ranks.append({'rank':rank, 'mode':self.mode, 'replays':events})
        trace = put(self.root / 'trace.json', {'requested_mode':self.mode,'tp_size':self.size,'status':'completed',
              'response_id':self.identifier, 'forwards':[{**self.step, 'ranks':ranks}]})
        return {'requests':[{'response_id':self.identifier, 'trace':trace}]}
