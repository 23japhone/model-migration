"""Exercise real comparison subprocesses through the customer entry."""
from pathlib import Path
import sys
import unittest

from .test_w8a8_precision import cpu, material, projection

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tensor_stage_cases'))
sys.path.insert(0, str(next((cpu.REPO/'skills').rglob('verify-agent/scripts/verify.py')).parent))
from build_tensor_stage_fixture import get, put, token_bundle
from l0_fixture import runtime
from test_customer_module_cpu import predictions_for_phase


def declaration(mode):
    spec = {'num_bits':8, 'type':'int', 'symmetric':True}
    recipe = {'quant_method':'compressed-tensors', 'format':'int-quantized', 'config_groups': {
        'group_0': {'targets':['Linear'], 'weights':{**spec, 'strategy':'channel', 'dynamic':False},
                    'input_activations':{**spec, 'strategy':'token' if mode == 'dynamic' else 'tensor',
                                         'dynamic':mode == 'dynamic'}}}}
    return {'method':'compressed-tensors', 'configs':{'config.json:quantization_config':recipe}}


def gpu_record(source, mode, identity, devices):
    from migration_contracts.w8a8 import CUDA_SCHEME
    from verification.gpu_capture.offline.package import seal_token
    from verification.gpu_capture.record import vector
    from types import SimpleNamespace
    folder = Path(source['path']).parent
    original = get(source)
    case = {key:original[key] for key in ('subset','sample_id')}
    prefix = original['prompt_token_ids'][:]
    directories = [folder/f'rank-{rank}' for rank in range(len(devices))]
    for directory in directories:
        directory.mkdir()
    for step, token in enumerate(original['output_token_ids']):
        frame = {'output_index':step, 'trace_id':'single-trace', 'forward_id':f'f{step}', 'internal_id':'test'}
        ids = prefix[:] if step == 0 else prefix[-1:]
        prediction = {'token_id':token, **{key:vector(directories[0], f'{key}-{step}', cpu.torch.tensor([original[key][step]]).float())
                                           for key in ('raw_logits','processed_probs')}}
        put(folder/f'accepted-{step}.json', {**frame, 'token_id':token})
        for rank, (device, directory) in enumerate(zip(devices, directories)):
            values = {'prediction':prediction} if rank == 0 else {}
            put(directory/f'frame-{step}.json', {**frame, 'rank':rank, 'device':device, 'input_ids':ids,
                'positions':list(range(len(prefix)-len(ids),len(prefix))), 'logits_indices':[len(ids)-1],
                'valid_count':len(ids), **values})
        prefix.append(token)
    completion = SimpleNamespace(token_ids=original['output_token_ids'], finish_reason='length', stop_reason=None)
    reply = SimpleNamespace(prompt_token_ids=original['prompt_token_ids'], finished=True, outputs=[completion])
    result = seal_token(folder, {'case':case, 'prompt_token_ids':original['prompt_token_ids'],
                                 'devices':list(devices), 'trace_id':'single-trace'}, reply)
    result['gpu_engine'] = {'dtype':'torch.bfloat16','quantization':'compressed-tensors',
                            'w8a8':{'mode':mode,'scheme':CUDA_SCHEME,'model_identity':identity,
                                    'layers':['model.layers.0.proj']}}
    if len(devices) > 1:
        result['gpu_engine']['w8a8']['rank_layers'] = [['model.layers.0.proj'] for _ in devices]
    return put(Path(source['path']), result)


def gpu_bundle(source, mode, identity, devices=('4',)):
    bundle = get(source)
    item, = bundle['cases']
    item['record'] = gpu_record(item['record'], mode, identity, devices)
    check = {**get(item['review']), 'record_sha256':item['record']['sha256']}
    item['review'] = put(Path(item['review']['path']), check)
    return put(Path(source['path']), bundle)


@unittest.skipUnless(cpu.torch, '需要 CPU PyTorch')
class W8A8Customer(unittest.TestCase):
    def check_diagnosis(self, mode, phase, fault):
        flow = runtime.flow(self, declaration(mode))
        first = flow.invoke([])
        npu, gpu = predictions_for_phase(flow.root, first['task_quality'][0]['report'], phase)
        gpu = gpu_bundle(gpu, mode, flow.protocol['model_identity'])
        fixture = material(self)
        row = projection(fixture, mode, fault)
        # This mock boundary substitutes collected device tensors. L0/L1 CPU and public CLIs run normally.
        capture = put(flow.root/'w8a8-fixture.json', {'modules':[row], 'l1_modules':[row], 'uncovered':[],
                     'topology':{'tp_size':1, 'devices':['0']}})
        with runtime.enabled(flow, capture):
            third = flow.invoke([npu,gpu], previous=first, tensor_only=True)
        case, = third['alignment_summary']['operator_tensor']['cases']
        self.assertEqual(case['result'], 'mismatch', case)
        l1, = case['l1']
        report = get(l1['api_report'])
        module, = report['modules']
        self.assertEqual(module['observed_execution']['device'], 'cpu')
        self.assertEqual(module['native']['status'], 'unavailable')
        self.assertEqual([a['boundary'] for a in report['failed_apis']], [fault])

    def test_static_prefill_and_dynamic_decode(self):
        for mode, phase, fault in (('static','prefill','quantize'), ('dynamic','decode','gemm')):
            with self.subTest(mode=mode, phase=phase):
                self.check_diagnosis(mode, phase, fault)

    def test_profile_drift_preserves_quality_and_token_results(self):
        flow = runtime.flow(self, declaration('static'))
        first = flow.invoke([])
        quality = first['task_quality'][0]['report']
        gpu = gpu_bundle(token_bundle(flow.root, quality, 'gpu'), 'dynamic', flow.protocol['model_identity'])
        second = flow.invoke([token_bundle(flow.root, quality, 'npu'),gpu], previous=first, tensor_only=True)
        self.assertEqual(second['alignment_summary']['token_prediction']['result'], 'mismatch')
        case, = second['alignment_summary']['operator_tensor']['cases']
        self.assertEqual(case['result'], 'insufficient_evidence')
        self.assertIn('同配方', case['reason'])
