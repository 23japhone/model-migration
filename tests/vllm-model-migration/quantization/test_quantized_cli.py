"""公开 verify CLI 到消费方的离线验收；替身只提供载体、worker 和 HTTP 事件。"""
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .fixture import Sample, VERIFY, put
from execution.receipts import verification
from execution import cli as stage_cli, runner as stage_runner
from coordination.runtime.receipts import migration_complete
from migration_contracts.quantized_receipt import check
from verification import cli, runner
from verification.runtime.capture import quantized


class VerifyCommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.sample = Sample(self.root/'worker', 1, 'eager')
        self.spec = json.loads((VERIFY/'assets/request.example.json').read_text())
        model = self.root / 'model'
        config = put(model/'config.json', {'architectures':['Synthetic'], 'quantization_config':{'quant_method':'custom'}})
        weights = model/'model.safetensors'
        weights.write_bytes(b'fixture')
        self.spec['model'].update(root=str(model), files={'config.json':config['sha256'],
            weights.name:sha256(weights.read_bytes()).hexdigest()}, quantization=self.sample.info)
        self.spec['service']['docker']['mounts'][0]['source'] = str(model)
        command = self.spec['service']['command']
        command[command.index('--dtype')+1] = 'float16'
        self.spec['worker_capture'] = {'adapter':'quantization_eager','output_root':str(self.sample.root)}

    def fake_prepare(self, request, resource, attempt, manifest):
        request['_capture_preparation'] = {'status':'prepared', 'reason':'offline fixture', 'quantization':self.sample.declaration, 'config':{'path':str(self.sample.root/'config.json')}}

    def fake_capture(self, request, resource, attempt):
        handoff = {'resource':resource, 'workers':{}, 'model':request['model']}
        put(attempt/'deployment-handoff.json', handoff)
        return handoff

    def fake_tool_environment(self, request, resource, spec, folder):
        self.assertEqual(spec['executable_realpath'], sys.executable)
        result = {'packages': {name: {'status': 'reused'} for name in spec['packages']}}
        put(folder / 'debug-tool-preparation.json', result)
        return result

    def execute(self):
        path = self.root/'verify.json'
        put(path, self.spec)
        with ExitStack() as stack:
            argv = ['verify.py','--request',str(path),'--work-root',str(self.root/'reports'),'--run-id','fixture']
            stack.enter_context(patch.object(sys, 'argv', argv))
            for name in ('launch','check_registration','validate','final_handoff','stop','failure_logs'):
                stack.enter_context(patch.object(runner.carrier, name, return_value={}))
            for name, value in [('prepare',{'ownership':'owned','kind':'process'}), ('inspect_runtime',{'executable_realpath':sys.executable})]:
                stack.enter_context(patch.object(runner.carrier, name, return_value=value))
            stack.enter_context(patch.object(runner.carrier,'resolve_devices',side_effect=lambda request,*_:request))
            stack.enter_context(patch.object(runner.carrier,'capture',side_effect=self.fake_capture))
            stack.enter_context(patch.object(runner.debug_tools.transport, 'service_run', side_effect=self.fake_tool_environment))
            stack.enter_context(patch.object(runner,'prepare_worker_capture',side_effect=self.fake_prepare))
            stack.enter_context(patch.object(quantized,'members',return_value=self.sample.workers))
            stack.enter_context(patch.object(runner,'execute',return_value=[self.sample.case]))
            output = stack.enter_context(redirect_stdout(StringIO()))
            code = cli.main()
        result = json.loads(output.getvalue())
        return code, json.loads(Path(result['report_path']).read_text())

    def stage_input(self):
        model = self.spec['model']
        target = {'vllm':'1.0', 'vllm_ascend':'2.0'}
        self.spec['runtime']['versions'] = {'vllm':'1.0', 'vllm-ascend':'2.0'}
        pre = {'target':target, 'features':['eager'], 'model':{'path':model['root'], 'modalities':['text'],
               'task':'generate', 'dtype':'float16', 'quantization':'custom'}}
        asset = {**pre['model'], 'scope':'full', 'files':[{'path':name, 'sha256':digest}
                 for name, digest in model['files'].items()]}
        base = {'run_id':'fixture', 'schema_version':'1.0', 'evidence':{}, 'uncovered':[], 'status':'completed'}
        ready = {'status':'completed','conclusions':{'assets':'pass'}}
        preparation = {**base, 'task_id':'vllm-migration-prepare','inputs':{'target':target},
            'conclusions':{'preparation':'pass','assets':'pass','version_materials':'pass'},
            'tasks':{'model':{**ready,'asset':asset},'image':{**ready,'asset':{'image_id':self.spec['service']['docker']['image_id']}}}}
        supported = 'supported_candidate'
        precheck = {**base, 'task_id':'vllm-model-precheck', 'inputs':pre, 'conclusions':{'version_materials':'pass'},
            'details':{'route':supported,'selected_architecture':'Synthetic',
            'support_matrix':[{'architecture':'Synthetic','route':supported}], 'model':{
                'config_sha256':model['files']['config.json'], 'quantization_declaration':self.sample.info}}}
        stage = {'schema_version':'1.0', 'preparation':put(self.root/'prepared.json',preparation),
                 'precheck':put(self.root/'pre.json',pre), 'verify':put(self.root/'verify-template.json',self.spec)}
        return put(self.root/'stage.json',stage), precheck

    def test_stage_cli_through_quantized_deployment_handoff(self):
        stage, precheck = self.stage_input()
        def child(name, spec, attempt, run_id, timeout, **kwargs):
            if name == 'precheck':
                return precheck, put(self.root/'precheck-result.json',precheck)
            self.assertEqual(name, 'verify')
            self.spec = spec
            code, raw = self.execute()
            self.assertEqual(code, 0, raw)
            return raw, put(Path(raw['report_path']),raw)
        argv = ['execute.py','--request',stage['path'],'--work-root',str(self.root/'stage-reports'),'--run-id','fixture']
        with patch.object(stage_runner, 'delegate', side_effect=child), patch.object(sys, 'argv', argv):
            with redirect_stdout(StringIO()) as output:
                code = stage_cli.main()
        manifest = json.loads(Path(json.loads(output.getvalue())['manifest']).read_text())
        self.assertEqual(code, 0, manifest['errors'])
        receipt = manifest['tasks']['verify']['receipt']
        raw = json.loads(Path(receipt['path']).read_text())
        migration_complete(manifest, raw)
        handoff = json.loads(Path(manifest['deployment']['path']).read_text())
        self.assertEqual(handoff['debug_tools'], raw['detailed_report']['debug_tools'])
        self.assertEqual(handoff['quantization']['sha256'], raw['detailed_report']['quantization_sha256'])

    def test_public_verify_through_evidence_reuse_and_tamper(self):
        code, report = self.execute()
        self.assertEqual((code,report['status'],report['conclusions']['quantization']), (0,'completed','pass'))
        self.assertTrue(verification(report))
        Path(report['evidence']['quantization']).write_text('{}')
        with self.assertRaisesRegex(ValueError, '摘要'):
            check(report)

    def test_quantization_fallback_even_when_http_passes(self):
        self.sample.workers[0]['inventory']['layers']['linear']['status'] = 'float'
        code, report = self.execute()
        self.assertEqual(code, 1)
        self.assertEqual(report['conclusions']['functional_protocol'], 'pass')
        self.assertEqual(report['conclusions']['quantization'], 'fail')

    def test_worker_using_another_declaration_blocks_acceptance(self):
        self.sample.workers[0]['declaration_sha256'] = 'f' * 64
        code, report = self.execute()
        self.assertEqual((code,report['conclusions']['quantization']), (3,'not_evaluated'))

    def test_missing_worker_record_blocks_acceptance(self):
        self.sample.frame_file(0).unlink()
        code, report = self.execute()
        self.assertEqual((code,report['status'],report['conclusions']['quantization']), (3,'blocked','not_evaluated'))

    def test_old_receipt_cannot_supply_quantized_result(self):
        code, report = self.execute()
        self.assertEqual(code, 0)
        del report['conclusions']['quantization']
        with self.assertRaises(ValueError):
            check(report, 'custom')
        del report['inputs']['model']['quantization']
        with self.assertRaises(ValueError):
            check(report)
        with self.assertRaises(ValueError):
            check(report, 'custom')
