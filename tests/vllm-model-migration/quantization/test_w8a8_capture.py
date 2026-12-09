"""Exercise real dispatcher hooks with CPU implementations of the supported ABI."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_w8a8_precision import cpu
from .test_w8a8_customer import declaration


@unittest.skipUnless(cpu.torch, '需要 CPU PyTorch')
class W8A8Worker(unittest.TestCase):
    def setUp(self):
        from verification.runtime.capture.adapters.diagnostic.gate import ModuleGate
        from verification.runtime.capture.diagnostic.seal import rank_rows
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.gate = ModuleGate
        self.seal = rank_rows

    def library(self, namespace):
        library = cpu.torch.library.Library(namespace, 'FRAGMENT')
        self.addCleanup(library._destroy)
        return library

    def operators(self):
        torch = cpu.torch
        vllm, npu = self.library('vllm'), self.library('npu')
        vllm.define('quantize(Tensor x, Tensor s, Tensor inverse, Tensor z) -> Tensor')
        vllm.impl('quantize', lambda x,s,inverse,z: (x * inverse + z).round().to(torch.int8), 'CPU')
        npu.define('npu_dynamic_quant(Tensor x, Tensor? smooth_scales=None) -> (Tensor, Tensor)')
        npu.impl('npu_dynamic_quant', lambda x,smooth_scales=None: (x.to(torch.int8), torch.ones(x.size(0))), 'CPU')
        npu.define('npu_quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, Tensor? pertoken_scale=None, '
                   'Tensor? bias=None, ScalarType? output_dtype=None) -> Tensor')
        npu.impl('npu_quant_matmul', lambda x1,x2,scale,**kw: (x1.float() @ x2.float() * scale).bfloat16(), 'CPU')

    def model(self, mode):
        torch = cpu.torch
        from verification.runtime.capture.adapters.diagnostic.w8a8 import KINDS
        scheme_name = next(key for key, value in KINDS.items() if value == mode)
        scheme = type(scheme_name, (), {'__module__':'vllm_ascend.quantization.methods.w8a8.test'})()
        proj = torch.nn.Identity()
        proj.scheme = scheme
        proj.quant_method = SimpleNamespace(apply=lambda:None)
        proj.weight_scale = torch.tensor([.25])
        return torch.nn.Sequential(proj), proj

    def invoke(self, mode, level):
        torch = cpu.torch
        module, layer = self.model(mode)
        x = torch.tensor([[2., -1.]], dtype=torch.bfloat16)
        weight = torch.tensor([[3], [2]], dtype=torch.int8)
        io = SimpleNamespace(args=[x], kwargs={})
        plan = {'level':level, 'targets':[], 'w8a8_mode':mode}
        folder = self.folder/mode
        folder.mkdir()
        gate = self.gate(plan, folder, 0, module)
        if level == 'L1':
            from verification.runtime.capture.adapters.diagnostic.snapshots import input_digest
            digest = input_digest(gate.snap.tree(io.args, False), gate.snap.tree({}, False))
            target = {'rank':0, 'module_path':'0', 'occurrence':0, 'input_sha256':digest}
            plan['targets'] = [target]
            gate.targets['0', 0] = target
        with gate.w8a8.scope():
            gate.begin('linear', '0', layer, io)
            if mode == 'static':
                q = torch.ops.vllm.quantize(x, torch.tensor([.5]), torch.tensor([2.]), torch.tensor([0.]))
                scale, token = layer.weight_scale * .5, None
            else:
                q, token = torch.ops.npu.npu_dynamic_quant(x)
                scale = layer.weight_scale
            output = torch.ops.npu.npu_quant_matmul(q, weight, scale, pertoken_scale=token)
            gate.end('linear', SimpleNamespace(output=output))
        frame = {'tensor_errors':gate.errors, 'tensors':gate.rows, 'rank':0, 'forward_id':'f1'}
        rows, gaps = self.seal(folder, frame, folder/'no-native-dump', plan)
        self.assertFalse(gaps, gaps)
        return rows[0]

    def test_real_dispatcher_hooks_and_sealed_l1_without_native_dump(self):
        self.operators()
        for mode, level in (('static','L0'), ('dynamic','L1')):
            with self.subTest(mode=mode, level=level):
                row = self.invoke(mode, level)
                call = row['w8a8']
                self.assertEqual(call['mode'], mode)
                self.assertEqual(call['quantize']['output']['value_sha256'], call['matmul']['input']['value_sha256'])
                self.assertTrue(Path(row['args']['items'][0]['path']).is_file())
                if level == 'L1':
                    self.assertFalse(row['api_names'])
                    self.assertIn('isolated_unavailable', row)

    def test_gpu_profile_is_for_the_loaded_symmetric_int8_scheme(self):
        from migration_contracts.w8a8 import CUDA_SCHEME
        from verification.gpu_capture.offline.w8a8 import profile
        module, layer = self.model('dynamic')
        recipe, = declaration('dynamic')['configs'].values()
        runner = SimpleNamespace(get_model=lambda:module, model_config=SimpleNamespace(quantization='compressed-tensors',
                                 hf_config=SimpleNamespace(quantization_config=recipe)))
        self.assertFalse(profile(runner)['layers'])
        package, name = CUDA_SCHEME.rsplit('.', 1)
        layer.scheme = type(name, (), {'__module__':package, 'strategy':'channel', 'input_symmetric':True,
                            'is_static_input_scheme':False, 'kernel':object()})()
        self.assertEqual(profile(runner)['layers'], ['0'])
        layer.scheme.is_static_input_scheme = True
        self.assertFalse(profile(runner)['layers'])

    def test_gpu_tp_profiles_preserve_rank_layers_and_reject_recipe_drift(self):
        from verification.gpu_capture.offline.w8a8 import merge
        common = {'dtype':'torch.bfloat16','quantization':'compressed-tensors'}
        profile = {'mode':'static','scheme':'test','model_identity':'one'}
        engines = [{**common, 'w8a8':{**profile,'layers':layers}} for layers in (['b'],['a','b'])]
        record = merge(engines)['w8a8']
        self.assertEqual(record['layers'], ['a','b'])
        self.assertEqual(record['rank_layers'], [['b'],['a','b']])
        engines[1]['w8a8']['mode'] = 'dynamic'
        with self.assertRaisesRegex(ValueError, '配方'):
            merge(engines)

    def test_staged_worker_imports_w8a8_without_the_host_skill(self):
        from verification.runtime.capture.launch import stage
        receipt = {'config':{'path':str(self.folder/'config.json')}}
        stage(receipt)
        command = ('import sys; sys.path.insert(0, sys.argv[1]); '
                   'import adapters.diagnostic.gate; import adapters.aclgraph.diagnostic.quantization.capture')
        result = subprocess.run([sys.executable,'-I','-B','-c',command,str(self.folder)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_dispatcher_and_process_group_capture_real_local_operands(self):
        from verification.runtime.capture.adapters.diagnostic import w8a8_tp
        self.operators()
        torch = cpu.torch
        module, layer = self.model('dynamic')
        layer.__class__ = type('AscendRowParallelLinear', (torch.nn.Identity,),
                               {'__module__':'vllm_ascend.ops.linear'})
        layer.tp_rank, layer.tp_size = 0, 2
        layer.input_size, layer.input_size_per_partition, layer.output_size = 4, 2, 1
        layer.input_is_parallel, layer.reduce_results = False, True
        layer.skip_bias_add, layer.return_bias, layer.bias = False, False, None
        original = lambda input_: input_ + 1
        group = SimpleNamespace(all_reduce=original, all_gather=None, ranks=[0,1],rank_in_group=0,world_size=2)
        plan = {'level':'L0','targets':[], 'w8a8_mode':'dynamic','topology':{'npu':{'tp_size':2}}}
        gate = self.gate(plan, self.folder, 0, module)
        x = torch.tensor([[2., -1., 1., 0.]], dtype=torch.bfloat16)
        with patch.object(w8a8_tp, 'tp_group', return_value=group), gate.w8a8.scope():
            gate.begin('linear', '0', layer, SimpleNamespace(args=[x], kwargs={}))
            q, token = torch.ops.npu.npu_dynamic_quant(x[:,:2])
            weight = torch.tensor([[3],[2]], dtype=torch.int8)
            y = torch.ops.npu.npu_quant_matmul(q, weight, layer.weight_scale, pertoken_scale=token)
            out = group.all_reduce(input_=y)
            gate.end('linear', SimpleNamespace(output=out))
        self.assertIs(group.all_reduce, original)
        frame = {'tensor_errors':gate.errors,'tensors':gate.rows,'rank':0,'forward_id':'accepted'}
        rows, gaps = self.seal(self.folder, frame, self.folder/'no-native-dump', plan)
        self.assertFalse(gaps, gaps)
        row, = rows
        quant = row['w8a8']
        self.assertEqual(quant['tp']['input_partition'], [0,2])
        collective = quant['collective']
        self.assertEqual(collective['members'], [0,1])
        self.assertEqual(quant['matmul']['output']['value_sha256'], collective['input']['value_sha256'])
        self.assertEqual(row['output']['value_sha256'], collective['output']['value_sha256'])
