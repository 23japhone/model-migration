"""Drive the public capture-session lease across two source-verified synthetic TP ranks."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from worker_capture.parallel_cases import test_precision_tp as fixture
from worker_capture.session_fixture import deployment, isolated_bundle, write


def read(path):
    return json.loads(path.read_text())


def diagnostic_deployment(root, endpoint, physical_devices):
    source,runtime = deployment(root,endpoint,physical_devices=physical_devices)
    path = Path(source['path'])
    report = read(path)
    handoff_file = Path(report['evidence']['handoff'])
    handoff = read(handoff_file)
    prep_file = Path(handoff['worker_capture']['receipt']['path'])
    prep = read(prep_file)
    adapter_files = {**prep['adapter_files'],'diagnostic/gate.py':'fixture-digest'}
    prep_ref = write(prep_file,{**prep,'adapter_files':adapter_files})
    for role in ('worker','frontend','engine'):
        ready = runtime/(role+'.json')
        write(ready,{**read(ready),'adapter_files':adapter_files})
    capture = {**handoff['worker_capture'],'receipt':prep_ref}
    handoff_ref = write(handoff_file,{**handoff,'worker_capture':capture})
    report['detailed_report'].update(worker_capture=capture,handoff_sha256=handoff_ref['sha256'])
    return write(path,report),runtime


class ModuleSession(fixture.TargetSession):
    def make_plan(self):
        plan = super().make_plan()
        plan.pop('calls')
        diagnostic = {k:plan[k] for k in ('case','position','phase','prefix_token_ids','model_identity','prompt_token_ids')}
        diag = write(self.root/'diagnostic.json',{**diagnostic,'format':'npu-cpu-diagnostic-request-v1',
                     'prediction_evidence_kind':{'npu':'runtime','gpu':'runtime'}})
        return {**plan,'format':'npu-cpu-worker-plan-v1','diagnostic_request':diag,'level':'L0','targets':[]}

    def add_frame(self, step, pos, count, idx):
        super().add_frame(step,pos,count,idx)
        if idx != self.target:
            return
        for rank in range(self.size):
            folder = self.folder/f'rank{rank}'
            fid = self.fids[-1]
            files = [folder/f'end-{fid}.json']
            if rank == 0:
                files += [folder/f'{fid}.json',folder/f'prediction-{idx}.json']
            for path in files:
                data = read(path)
                row = {'module_path':'proj','rank':rank,'ordinal':1,'occurrence':0,'module_type':'fixture.Linear',
                       'args':{'kind':'tuple','items':[]},'kwargs':{'kind':'dict','items':{}},'output':float(rank),
                       'training':False,'parameters':{},'buffers':{},'reference_hint':{'kind':'unresolved'},
                       'input_sha256':hashlib.sha256(b'{"args":{"items":[],"kind":"tuple"},"kwargs":{"items":{},"kind":"dict"}}').hexdigest()}
                write(path,{**data,'tensors':[row]})


class ApiSession(ModuleSession):
    def make_plan(self):
        plan = super().make_plan()
        diag_file = Path(plan['diagnostic_request']['path'])
        diag = write(diag_file,{**read(diag_file),'tensor_tolerances':{'floating_overrides':{}}})
        target = {'module_path':'proj','rank':1,'occurrence':0,'input_sha256':'1'*64}
        l0 = write(self.root/'l0.json',{'level':'L0','diagnostic_request':diag,'modules':[target],'evidence_kind':'runtime'})
        report = write(self.root/'l0-report.json',{'task_id':'vllm-precision-compare','operation':'module-cpu',
                     'format':'npu-cpu-module-report-v1','result':'mismatch','diagnostic_request':diag,'capture':l0,
                     'failed_modules':[target]})
        return {**plan,'diagnostic_request':diag,'level':'L1','l0_report':report,'targets':[target]}

    def add_frame(self, step, pos, count, idx):
        super().add_frame(step,pos,count,idx)
        if idx != self.target:
            return
        fid = self.fids[-1]
        api, module = 'Torch.cos.7.forward','Module.proj.Linear.forward.0'
        for rank in range(self.size):
            folder = self.folder/f'rank{rank}'
            files = [folder/f'end-{fid}.json']
            if rank == 0:
                files += [folder/f'{fid}.json',folder/f'prediction-{idx}.json']
            for path in files:
                frame = read(path)
                rows = [{**frame['tensors'][0],'api_names':[api],'native_name':module,'input_sha256':'1'*64}] if rank == 1 else []
                write(path,{**frame,'tensors':rows})
        native = self.runtime/'dump/native/step17/rank1'
        (native/'dump_tensor_data').mkdir()
        (native/'dump_tensor_data'/'real.pt').write_bytes(b'fixture tensor')
        leaf = {'type':'torch.Tensor','dtype':'torch.float32','shape':[2],'data_name':'real.pt'}
        write(native/'dump.json',{'task':'tensor','level':'mix','framework':'pytorch','dump_data_dir':'/fixture',
                                  'data':{api:{'input_args':[leaf],'input_kwargs':{},'output':[leaf]}}})
        write(native/'construct.json',{api:module})


class ModuleSessionTests(unittest.TestCase):
    def test_l1_seals_only_one_failed_rank_with_bound_native_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fixture,'deployment',diagnostic_deployment):
            root = Path(tmp).resolve()
            runtime = ApiSession(root,isolated_bundle(root),2,'tensor_alignment')
            receipt = runtime.call(runtime.seal)
            bundle = read(Path(receipt['tensor_bundle']['path']))
            self.assertEqual(bundle['level'],'L1')
            self.assertEqual(bundle['uncovered'],[])
            row, = bundle['modules']
            self.assertEqual((row['rank'],row['module_path'],row['api_names']),(1,'proj',['Torch.cos.7.forward']))
            dump = read(Path(row['dump_json']['path']))
            self.assertEqual(set(dump['data']),set(row['api_names']))
            self.assertEqual(Path(row['dump_files'][0]['path']).read_bytes(),b'fixture tensor')
            runtime.call({'operation':'end','source':runtime.session})

    def test_seal_binds_both_ranks_and_actual_prediction_to_selected_position(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fixture,'deployment',diagnostic_deployment):
            root = Path(tmp).resolve()
            runtime = ModuleSession(root,isolated_bundle(root),2,'tensor_alignment')
            receipt = runtime.call(runtime.seal)
            bundle = read(Path(receipt['tensor_bundle']['path']))
            self.assertEqual(bundle['format'],'npu-cpu-worker-capture-v1')
            self.assertEqual(bundle['topology'],{'tp_size':2,'devices':runtime.devices})
            self.assertEqual([m['rank'] for m in bundle['modules']],[0,1])
            self.assertEqual(bundle['prediction']['token_id'],runtime.tokens[0])
            self.assertTrue(Path(bundle['prediction']['raw_logits']['path']).is_file())
            self.assertEqual({m['forward_id'] for m in bundle['modules']},{runtime.fids[1]})
            runtime.call({'operation':'end','source':runtime.session})
