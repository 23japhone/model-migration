"""Portable GPU evidence and single-host TP deployment through the customer entry."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

if __package__:
    from . import test_stage_token
else:
    import test_stage_token

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path.insert(0, str(ROOT / 'scripts'))


class HandoffTests(unittest.TestCase):
    def test_tp_capture(self):
        from customer_workflow.token_alignment.deployment import prepare_capture
        with tempfile.TemporaryDirectory() as temp:
            for size in (1, 2, 4, 8):
                directory = Path(temp).resolve() / str(size)
                request = {'npu': {'devices': list(range(size))}, 'runtime': {'versions': {'vllm': '0.20.2'}},
                           'service': {'ownership': 'owned', 'command': ['vllm', '--tensor-parallel-size', str(size)],
                                       'docker': {'mounts': []}}}
                prepare_capture(request, directory, lambda: ['--no-async-scheduling'])
                self.assertEqual(request['worker_capture']['output_root'], str(directory))
                self.assertIn('--no-async-scheduling', request['service']['command'])

    def test_moved_bundle_compares_via_customer_evidence(self):
        from customer_workflow.token_alignment.stage import bundles
        stage = test_stage_token.TokenStage()
        stage.setUp()
        self.addCleanup(stage.doCleanups)
        bundle = json.loads(Path(stage.bundle('gpu', synthetic=True)['path']).read_bytes())
        root = stage.directory
        transfer = root / 'export'
        transfer.mkdir()
        for name in ('record', 'review'):
            source = bundle['cases'][0][name]
            path = Path(source['path'])
            path.rename(transfer / path.name)
            source['path'] = path.name
        stage.put('export/bundle.json', bundle)
        delivery = root / 'imported'
        transfer.rename(delivery)
        from coordination.runtime.sources import ref
        gpu = bundles({'evidence': [ref(delivery / 'bundle.json')]}, stage.report)
        _, _, report = stage.run_stage([*gpu, stage.bundle('npu')])
        self.assertEqual(report['cases'][0]['result'], 'aligned')
        bundle['cases'][0]['record']['path'] = '../imported/gpu.json'
        bad = stage.put('imported/escape.json', bundle)
        _, _, report = stage.run_stage([bad, stage.bundle('npu')])
        self.assertEqual(report['cases'][0]['result'], 'insufficient_evidence')

    def test_missing_gpu_exports_the_actual_selected_prompt_without_a_model_service(self):
        import hashlib
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        stage = test_stage_token.TokenStage()
        stage.setUp()
        self.addCleanup(stage.doCleanups)
        folder = stage.directory / 'tiny-model'
        folder.mkdir()
        engine = Tokenizer(models.WordLevel({'[UNK]': 0, 'first': 1, 'selected': 2}, unk_token='[UNK]'))
        engine.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine, unk_token='[UNK]')
        tokenizer.chat_template = '{{ messages[0].content }}'
        tokenizer.save_pretrained(folder)
        files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
        identity = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        model = {'root': str(folder), 'files': files, 'weight_files': []}
        handoff = stage.put('handoff.json', {'model': model})
        deployment = stage.put('deployment.json', {'task_id': 'verify-agent', 'status': 'completed', 'success': True,
                               'inputs': {'model': model}, 'evidence': {'handoff': handoff['path']},
                               'detailed_report': {'handoff_sha256': handoff['sha256']}})
        generation = {'temperature': 0, 'max_tokens': 1}
        protocol = {'dataset': 'exam', 'model_identity': identity, 'generation_config': generation}
        measured = stage.put('measurement.json', {'format': 'task-quality-native-v1', 'hardware': 'npu',
                             'protocol': protocol, 'static_conditions': {}, 'topology': {'tp_size': 2, 'devices': ['4','2']}})
        inputs = {'protocol': protocol, 'measurement': {'evaluator': {'python': sys.executable},
                                                        'deployment': deployment}}
        samples = stage.put('samples.json', [{'input': [{'role': 'user', 'content': word}]}
                                             for word in ('first', 'selected')])
        before = stage.put('service-before.json', {'generation': {'--generation-config': 'vllm'}})
        details = {'context_validation':'pass', 'hardware':'npu', 'stable_samples': {'math': [7, 2]},
                   'tasks':[{'subset':'math','sample_ids':[0,1],'sample_snapshot':samples}],
                   'files': {item['path']:item['sha256'] for item in (samples, before)}}
        receipt = stage.put('receipt.json', {'task_id':'verify-agent-plus','operation':'quality-run',
                            'report_path':str(stage.directory/'receipt.json'), 'status':'completed',
                            'evidence':{'quality_evidence':measured}, 'inputs':inputs, 'detailed_report':details,
                            'conclusions':{'evaluation_validity':'pass'}})
        stage.report = stage.quality(stage.rows, {'measurement':measured, 'receipt':receipt})
        summary, _, diagnostics = stage.run_stage()
        self.assertIn('gpu_request', summary, diagnostics)
        gpu = json.loads(Path(summary['gpu_request']['path']).read_bytes())
        self.assertEqual(gpu['quality_report_sha256'], stage.report['sha256'])
        self.assertEqual(gpu['model_files'], files)
        self.assertEqual(gpu['cases'], [{'sample_id':2,'subset':'math','prompt_token_ids':[2],
                                        'generation_config':generation}])
        self.assert_frozen_source_binding(stage, gpu, summary['gpu_request'])

    def assert_frozen_source_binding(self, stage, issued, source):
        from coordination.runtime.sources import ref
        folder = stage.directory / 'portable'
        folder.mkdir()
        (folder/'request.json').write_bytes(Path(source['path']).read_bytes())
        bundle = json.loads(Path(stage.bundle('gpu', synthetic=True)['path']).read_bytes())
        case = bundle['cases'][0]
        case.pop('review')
        record = json.loads(Path(case['record']['path']).read_bytes())
        record['prompt_token_ids'] = issued['cases'][0]['prompt_token_ids']
        case['record'] = {**stage.put('portable/record.json', record), 'path':'record.json'}
        bundle['source'] = {**ref(folder/'request.json'), 'path':'request.json'}
        _, _, accepted = stage.run_stage([stage.put('portable/bundle.json', bundle)])
        self.assertEqual(accepted['cases'][0]['evidence_kind'], {'gpu':'synthetic'})
        issued['cases'][0]['generation_config']['max_tokens'] = 99
        bundle['source'] = {**stage.put('portable/request.json', issued), 'path':'request.json'}
        _, _, rejected = stage.run_stage([stage.put('portable/bundle.json', bundle)])
        self.assertEqual(rejected['cases'][0]['evidence_kind'], {})
        self.assertTrue(any('请求摘要' in gap['reason'] for gap in rejected['uncovered']))
