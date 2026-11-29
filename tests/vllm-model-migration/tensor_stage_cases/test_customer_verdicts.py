"""通过客户 CLI 验收三阶段。设备采集使用本地夹具，分数与张量走实际比较器。"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_customer_dispatch import CustomerEntryFixture, SKILL
from build_tensor_stage_fixture import bind, get, put, token_bundle
from customer_workflow.quality import stage
from customer_workflow.state import identity

sys.path.insert(0, str(SKILL / 'skills/vllm-precision-align/scripts'))
from quality_stage import runner as quality_stage

run_quality = stage.run_one


class CustomerVerdicts(CustomerEntryFixture):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        score = {'metric': 'accuracy', 'gpu_score': 0.8,
                 'sample_results': [{'subset': 'main', 'sample_id': 2, 'score': 1}]}
        baseline = {'dataset': 'custom_qa', 'scores': [score]}
        self.raw = {'model': {}, 'environment': {}, 'accuracy': {
            'datasets': [{'name': 'custom_qa', 'evaluator': 'evalscope', 'path': str(self.root/'custom_qa')}], 'gpu_baselines': [baseline],
            'token_alignment': {'raw_logits': {'atol': 0}}}}
        self.protocol, self.deployment = self.fixture_model()
        measured = {'subset': None, 'metric': 'accuracy', 'value': 0.79, 'unit': 'ratio', 'direction': 'higher',
                    'aggregation': 'mean', 'sample_kind': 'binary', 'samples': [
                        {'subset': 'main', 'sample_id': 2, 'score': 0}]}
        static = {'chat_template_sha256': 'b'*64, 'tokenizer_sha256': 'c'*64, 'server_generation': {'overrides': {}}}
        native_inputs = {'deployment': self.deployment}
        self.original = put(self.root/'ordinary-original.json', {'task_id':'verify-agent-plus', 'operation':'run',
                    'status':'completed', 'conclusions':{'evaluation_validity':'pass'},
                    'detailed_report':{'hardware':'npu'}, 'inputs':native_inputs})
        self.native = {'measurement':native_inputs, 'protocol':self.protocol}
        measured.update(subset='main', count=100, selector= self.protocol['metrics']['accuracy']['selector'])
        self.projection = put(self.root/'npu-measurement.json', {'format': 'task-quality-native-v1', 'hardware': 'npu',
                              'protocol': self.protocol, 'scores': [measured], 'static_conditions': static, 'ordinary_sources': {'main':self.original}})

    def fixture_model(self):
        root = self.root / 'unavailable-weights'
        root.mkdir()
        files = {'config.json': put(root/'config.json', {})['sha256'], 'model.safetensors': 'f'*64}
        model = {'root': str(root), 'weight_files': ['model.safetensors'], 'files': files}
        handoff = put(self.root/'handoff.json', {'model': model})
        deployment = put(self.root/'deployment.json', {'task_id': 'verify-agent', 'status': 'completed', 'success': True,
                         'inputs': {'model': model}, 'evidence': {'handoff': handoff['path']},
                         'detailed_report': {'handoff_sha256': handoff['sha256']}})
        metrics = {'accuracy': {'unit': 'ratio', 'direction': 'higher', 'selector': {'name': 'acc', 'aggregation': 'mean'},
                                'sample_metric': 'acc', 'sample_kind': 'binary'}}
        return {'dataset': 'custom_qa', 'subsets':['main'], 'model_identity': identity(files), 'metrics': metrics,
                'generation_config': {'temperature': 0}}, deployment

    def native_measurement(self, action, request, label):
        native = put(self.root/(label+'.json'), {
            'task_id': 'verify-agent-plus', 'operation': 'quality-analyze' if action == 'analyze' else action,
            'status': 'completed', 'inputs': request, 'conclusions': {'evaluation_validity': 'pass'},
            'detailed_report': {'hardware': 'npu', 'ordinary_sources':{'main': self.original},
                    'native_requests': {'main':self.native}, 'static_by_subset': {'main':get(self.projection)['static_conditions']},
                    'stable_samples':{'main':[2]}},
 'evidence': {'quality_evidence': self.projection}})
        return native, self.projection

    def quality_entry(self, session, key, skill, request, root, action):
        # 在同一进程进入质量阶段，以便仅替换原生设备测量。其比较器和后续阶段均执行公开 CLI。
        code, result = quality_stage.run(quality_stage.validate(request), root, 'customer', action)
        self.assertEqual(code, 0, result)
        receipt = bind(Path(result['manifest']))
        session.step(key, 'completed', receipt=receipt, request=session.artifact(key, request))
        return get(receipt)

    def measured(self, session, baseline, root, index):
        with patch.object(stage.selection, 'candidates', return_value=({'main': self.original}, [])), \
                patch.object(quality_stage.Children, 'native', side_effect=self.native_measurement), \
                patch.object(stage, 'execute', side_effect=self.quality_entry):
            return run_quality(session, baseline, root, index)

    def test_custom_task_from_ordinary_accuracy_to_diagnostic_request(self):
        self.raw['accuracy']['gpu_baselines'][0]['scores'][0]['gpu_score'] = '80%'
        shared = get(self.projection)
        shared['protocol'] = {key: value for key, value in self.protocol.items() if key != 'model_identity'}
        self.projection = put(Path(self.projection['path']), shared)
        first = self.invoke([])
        source = first['task_quality'][0]['report']
        score = get(source)['scores'][0]
        self.assertEqual((score['drop'], score['target']['max_drop'], score['precision_target']), (0.01, 0.008, 'fail'))
        self.assertEqual(score['target_source'], 'default_relative')
        self.assertEqual([c['precision_target'] for c in score['comparisons']], ['fail', 'fail'])
        refs = [token_bundle(self.root, source, side) for side in ('gpu', 'npu')]
        second = self.invoke(refs, previous=first, tensor_only=True)
        case = get(second['token_alignment'][0]['token_report'])['cases'][0]
        self.assertEqual((case['sample_id'], case['first_anomalous_token'], case['result']), (2, 2, 'mismatch'))
        self.assertNotIn('cpu_check', case)
        row = second['tensor_alignment'][0]
        self.assertEqual((row['comparison_result'], row['target_status']), ('awaiting_collection', 'not_evaluated'))
        request = get(row['diagnostic_requests'][0])
        self.assertEqual(request['hardware'], ['npu','cpu'])
        self.assertEqual(request['npu_replay']['receipt'], self.original)
        self.assertEqual(request['npu_replay']['native_request'], self.native)
        self.assertEqual(request['model_identity'], self.protocol['model_identity'])
        self.assertEqual(request['model']['deployment'], self.deployment)
        self.assertEqual(request['collection']['module']['npu'], 'msprobe_L0')
        self.assertEqual(request['collection']['operator']['reference'], 'acc_check_cpu')
        self.assertEqual(request['prediction_evidence_kind'], {'gpu':'synthetic', 'npu':'synthetic'})
        self.assertEqual(request['quality_evidence']['ordinary_sources'], {'main':self.original})
        self.assertEqual(request['tensor_tolerances']['basis'], 'per_tensor_dtype')
        self.assertEqual(get(bind(Path(second['evidence']['manifest'])))['tensor_alignment'][0], row)
