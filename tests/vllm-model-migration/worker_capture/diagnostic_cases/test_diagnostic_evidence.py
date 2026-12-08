"""Real-data native projections, target prediction reproduction and retained L0 authority."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[4]
VERIFY = next((ROOT/'skills').rglob('verify-agent/scripts/verify.py'))
PLUS = next((ROOT/'skills').rglob('verify-agent-plus/scripts/validator.py'))
sys.path.insert(0,str(VERIFY.parent))


sys.path.insert(0,str(PLUS.parent))
from precision.diagnostic_capture import reproduction
from precision.diagnostic_capture.request import authorize_targets
from precision.quality.protocol import ref
from verification.runtime.capture.diagnostic.native import package


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def save(self,name,value):
        path = self.root/name
        path.write_text(json.dumps(value))
        return ref(path)

    def test_acc_check_projected_real_files_and_scope(self):
        native = self.root/'rank0'
        native.mkdir()
        tensors = native/'dump_tensor_data'
        tensors.mkdir()
        (tensors/'x.pt').write_bytes(b'native-tensor')
        leaf = {'type':'torch.Tensor','data_name':'x.pt','shape':[1],'dtype':'torch.float32'}
        row = {'input_args':[leaf],'input_kwargs':{},'output':[leaf]}
        mod = 'Module.layer.Linear.forward.1'
        good,foreign,missing = ('Torch.add.2.forward','Torch.add.3.forward','Torch.cos.1.forward')
        self.save('rank0/dump.json',{'framework':'pytorch','task':'tensor','level':'mix',
                  'dump_data_dir':'/container/dump_tensor_data',
                  'data':{good:row,foreign:row,missing:{**row,'input_args':[{k:v for k,v in leaf.items() if k!='data_name'}]}}})
        self.save('rank0/construct.json',{good:'sub', 'sub':mod,foreign:'other',missing:mod})
        bundle,gaps = package({'api_names':[good,foreign,missing],'native_name':mod},native,self.root/'out')
        data = json.loads(Path(bundle['dump_json']['path']).read_text())
        self.assertEqual(list(data['data']),[good])
        self.assertEqual(Path(bundle['dump_files'][0]['path']).parent.name,'dump_tensor_data')
        self.assertEqual({r['api'] for r in gaps},{foreign,missing})

    def test_reproduction_compares_original_full_vectors_with_frozen_atol(self):
        base = {'subset':'s','sample_id':5,'prompt_token_ids':[1],'output_token_ids':[0],'raw_logits':[[2,1]],
                'processed_probs':[[0.75,0.25]],'evidence_kind':'runtime','stop_reason':'length'}
        source = self.save('original.json',base)
        diag = {'case':{'subset':'s','sample_id':5},'prefix_token_ids':[1],'position':1,
                'token_alignment':{'raw_logits':{'atol':0.01},'processed_scores':{'atol':0.01}},'predictions':{'npu':source}}
        for idx,(change,expected) in enumerate(((0.005,'reproduced'),(0.5,'not_reproduced'))):
            folder=self.root/str(idx)
            folder.mkdir()
            data=folder/'raw.bin'
            data.write_bytes(struct.pack('<2f',2+change,1))
            capture={'prediction':{'raw_logits':{**ref(data),'dtype':'float32','size':2},
                                   'processed_probs':[0.75,0.25],'token_id':0}}
            value = reproduction.compare(folder,diag,capture)
            self.assertEqual(value['status'],expected)
            self.assertEqual(value['original'],source)

    def test_l1_requires_this_attempt_and_exact_failed_target(self):
        from worker_capture.diagnostic_cases.l0_receipt_fixture import failed_report
        target={'module_path':'proj','rank':0,'occurrence':0,'input_sha256':'1'*64}
        diag={'position':2,'tensor_tolerances':{'source':'a','floating_overrides':{}}}
        request_ref, report = failed_report(self.root, diag, target)
        request = {'level':'L1','diagnostic_request':request_ref,'l0_report':report,'targets':[target]}
        authorize_targets(request)
        with self.assertRaises(ValueError):
            authorize_targets({**request,'targets':[{**target,'occurrence':1}]})
        foreign = self.save('other-tolerance.json',{**diag,'tensor_tolerances':{'source':'a','floating_overrides':{'atol':1}}})
        with self.assertRaises(ValueError):
            authorize_targets({**request,'diagnostic_request':foreign})
        archived = json.loads(Path(report['path']).read_bytes())
        archived.pop('execution')
        with self.assertRaisesRegex(ValueError, '容器'):
            authorize_targets({**request,'l0_report':self.save('archived.json', archived)})
