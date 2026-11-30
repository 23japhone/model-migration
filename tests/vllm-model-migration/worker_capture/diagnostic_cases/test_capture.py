"""同一次模块调用的前置快照、L1 原生范围和公开入口。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[4]
VERIFY = next((ROOT / 'skills').rglob('verify-agent/scripts/verify.py'))
PLUS = next((ROOT / 'skills').rglob('verify-agent-plus/scripts/validator.py'))
sys.path.insert(0, str(VERIFY.parent))


class CaptureContract(unittest.TestCase):
    def test_public_capture_plan_no_model_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            request = root / 'req.json'
            request.write_text(json.dumps({'schema_version':'1.0','diagnostic_request':{'path':'/absent', 'sha256':'1'*64},
                                           'level':'L0','targets':[]}))
            args = [sys.executable, '-B', str(PLUS), '--action','npu-cpu-capture','--request',str(request),
                    '--work-root',str(root/'work'),'--run-id','diag','--plan']
            result = subprocess.run(args, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root/'work').exists())


class Collector:
    def __init__(self):
        self.module_processor = SimpleNamespace(api_parent_node={})
        self.selected = []

    def should_collect(self, name, pid):
        return True

    def forward_input_data_collect(self, name, module, pid, module_input_output):
        if self.should_collect(name, pid):
            self.selected.append(name)

    def forward_output_data_collect(self, name, module, pid, module_input_output):
        pass


class GateTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest('测试要求已安装的 CPU PyTorch')
        from verification.runtime.capture.adapters.diagnostic.gate import ModuleGate
        self.gate = ModuleGate
        self.torch = torch
        self.module = torch.nn.Linear(2, 2)
        self.model = torch.nn.Sequential(self.module)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def drive(self, level, targets):
        from threading import get_ident
        folder = self.root / level
        folder.mkdir()
        gate = self.gate({'level':level,'targets':targets}, folder, 0, self.model)
        collector = Collector()
        x = self.torch.tensor([[1., 2.]])
        pid = os.getpid()
        with gate.intercept(collector):
            for i in range(2):
                name = f'Module.0.Linear.forward.{i}'
                io = SimpleNamespace(args=(x,),kwargs={},output=x+1)
                collector.forward_input_data_collect(name, self.module, pid, io)
                api = f'Torch.add.{i}.forward'
                collector.module_processor.api_parent_node[get_ident()] = name
                collector.forward_input_data_collect(api, None, pid, io)
                collector.forward_output_data_collect(api, None, pid, io)
                x.add_(1.)
                collector.forward_output_data_collect(name, self.module, pid, io)
        return gate, collector, folder

    def test_l0_persists_before_mutation_and_l1_only_selected_occurrence(self):
        gate, collector, folder = self.drive('L0', [])
        self.assertEqual(collector.selected, [])
        self.assertEqual(len(gate.rows), 2)
        row = gate.rows[0]
        leaf = row['args']['items'][0]
        tensor = self.torch.load(folder/leaf['path'], weights_only=True)
        self.assertEqual(tensor.tolist(), [[1., 2.]])
        self.assertEqual(leaf['value_sha256'], hashlib.sha256(tensor.numpy().tobytes()).hexdigest())
        self.assertEqual(row['reference_hint']['kind'], 'torch.nn.Linear')
        target = {k:gate.rows[1][k] for k in ('module_path','occurrence','rank','input_sha256')}
        narrowed, collector, _ = self.drive('L1', [target])
        self.assertEqual(collector.selected, ['Torch.add.1.forward'])
        self.assertEqual(narrowed.rows[0]['api_names'], collector.selected)
