"""客户 Docker 环境按选择与实际镜像分别绑定。"""
import json
import hashlib
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_customer_contract import customer
from customer_workflow import context, effects
from customer_workflow.contract import normalize
from customer_workflow.state import Session

RUNTIME = {'kind': 'docker', 'image_id': 'sha256:' + 'e' * 64, 'platform': 'linux/arm64'}


class CustomerContainerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        source = self.root / 'task.json'
        source.write_text(json.dumps(customer()))
        self.task = normalize(customer())
        self.session = Session(self.root / 'runs', source, self.task, 'r')

    def plan(self, **context_fields):
        return context.installation(context_fields, self.task, self.session.value)

    def test_default_and_explicit_image_do_not_require_host_python(self):
        self.assertEqual(self.plan().container, {})
        plan = self.plan(evalscope_install={'python': '/image/bin/python'},
                         evalscope_container={'image': 'example/python:3.12'})
        self.assertEqual(plan.container, {'image': 'example/python:3.12'})
        self.assertEqual(plan.options['python'], '/image/bin/python')
        self.assertIsNone(plan.problem)
        self.assertNotIn('image', plan.options)

    def install_first(self):
        result = {'method': 'install_evalscope', 'status': 'success', 'runtime': RUNTIME,
                  'python': '/data/evalscope-venv/bin/python', 'venv': '/data/evalscope-venv',
                  'versions': {'evalscope': '1.2'}, 'evalscope_version': '1.2',
                  'evalscope_executable': '/data/evalscope-venv/bin/evalscope', 'package': 'evalscope[perf]'}
        def install(session, key, owner, request, work_root):
            self.assertEqual(request['container'], {})
            req = session.artifact(key, request)
            rec = session.artifact(key+'-result', dict(operation=request['operation'], status='completed',
                                                       inputs=request, result=result))
            session.step(key, 'completed', request=req, receipt=rec)
            return result
        with patch.object(effects, 'operation', side_effect=install):
            effects.evaluator(self.session, 'evalscope', self.root, self.plan())
        return result

    def test_bound_container_cannot_resume_on_host_or_with_another_image(self):
        result = self.install_first()
        self.assertEqual(self.session.value['evalscope_environment']['runtime'], RUNTIME)
        self.assertEqual(self.plan().container, {})
        self.assertIn('新 run-id', self.plan(evalscope_container={'image':'another:tag'}).problem)
        with patch('customer_workflow.evaluation.probe.inspect',
                   return_value={'python': result['python'], 'prefix': result['venv'], 'version': '1.2'}), \
                patch.object(effects, 'operation') as operation:
            reused = effects.evaluator(self.session, 'evalscope', self.root, self.plan())
        self.assertEqual(reused, result)
        operation.assert_not_called()

    def test_probe_error_does_not_invalidate_but_confirmed_drift_does(self):
        from customer_workflow.evaluation import probe
        binding = {'python': '/only-in-image/bin/python', 'version': '1.2', 'runtime': RUNTIME}
        expect = dict(python=binding['python'], prefix='/only-in-image', version='1.2')
        for code, output, error in ((125, '', ValueError), (0, dict(missing_python=True), probe.Changed),
                                    (0, dict(**expect, paths_intact=False), probe.Changed),
                                    (0, dict(**expect, paths_intact=True), None)):
            result = subprocess.CompletedProcess([], code, json.dumps(output), '')
            with self.subTest(output=output), patch.object(probe.subprocess, 'run', return_value=result) as run:
                if error is None:
                    probe.check(self.session, {'venv': expect['prefix']}, binding)
                else:
                    with self.assertRaises(error) as failure:
                        probe.check(self.session, {'venv': expect['prefix']}, binding)
                    self.assertIs(type(failure.exception), error)
                self.assertEqual(run.call_args.args[0][0:2], ['docker', 'run'])
                self.assertIn(RUNTIME['image_id'], run.call_args.args[0])

    def test_functional_and_catalog_bind_the_environment(self):
        from customer_workflow.evaluation import routing
        from customer_workflow.compile.assets import check_evaluator
        from customer_workflow.compile.accuracy import evaluator_spec
        evaluator = {'runtime': RUNTIME, 'python': '/image/bin/python', 'version': '1.2'}
        observations = {'evaluators': {'evalscope': evaluator}}
        self.assertEqual(routing.functional_environment(observations), evaluator)
        with self.assertRaisesRegex(ValueError, '解释器'):
            routing.functional_environment({**observations, 'tokenizer_python': '/host/python'})
        with self.assertRaisesRegex(ValueError, '等待评测环境'):
            routing.functional_environment({'tokenizer_python': '/host/python'}, container_required=True)
        self.assertEqual(evaluator_spec(evaluator, 'evalscope', {})['runtime'], RUNTIME)
        snapshot = {'evaluator_version': '1.2', 'inputs': {'runtime': RUNTIME, 'evaluator_python': evaluator['python']}}
        check_evaluator(snapshot, evaluator)
        for runtime in (None, {**RUNTIME, 'image_id': 'sha256:'+'a'*64}):
            with self.assertRaisesRegex(ValueError, '镜像'):
                check_evaluator({**snapshot, 'inputs': {'runtime': runtime}}, evaluator)

    def test_quality_catalog_archives_container_source_and_reuses_frozen_content(self):
        from customer_workflow.quality import assets
        root = self.root / 'quality'
        code = b'adapter implementation'
        original = {'path': '/only-in-image/adapter.py', 'sha256': hashlib.sha256(code).hexdigest()}
        evaluator = {'python': '/only-in-image/python', 'version': '1.2', 'runtime': RUNTIME}
        capture = {'name': 'quiz', 'evaluator_version': '1.2', 'adapter_source': original, 'metadata': {}}

        def fake_call(argv, timeout, attempt, label):
            self.assertIn(RUNTIME['image_id'], argv)
            (attempt / 'adapter-source.py').write_bytes(code)
            return 0, json.dumps(capture)

        with patch.object(assets, 'call', side_effect=fake_call):
            first = assets.catalog_info({}, 'quiz', evaluator, root)
            second = assets.catalog_info({}, 'quiz', evaluator, root)
        self.assertEqual(first, second)
        self.assertEqual(first['adapter_source'], original)
        self.assertEqual(Path(first['adapter_evidence']['path']).read_bytes(), code)

    def test_failed_explicit_upgrade_preserves_success_and_failure_receipts_on_resume(self):
        from customer_workflow import runner
        first = self.install_first()
        original = dict(self.session.value['steps']['environment'])
        failure = {'status': 'failed', 'reason': 'test build failed'}
        with patch('customer_workflow.evaluation.probe.check'), patch.object(effects, 'call', return_value=(3, json.dumps(failure))):
            runner.guarded(self.session, 'environment', lambda: effects.evaluator(
                self.session, 'evalscope', self.root, self.plan(evalscope_install={'upgrade': True})))
        self.assertEqual(self.session.value['steps']['environment']['status'], 'blocked')
        self.assertEqual(self.session.value['steps']['environment']['receipt'], original['receipt'])
        self.assertEqual(self.session.value['steps']['environment_upgrade']['status'], 'failed')
        self.session = Session(self.root / 'runs', self.root / 'task.json', self.task, 'r', self.session.path)
        with patch('customer_workflow.evaluation.probe.check'), patch.object(effects, 'operation') as install:
            self.assertEqual(effects.evaluator(self.session, 'evalscope', self.root, self.plan()), first)
        install.assert_not_called()
        self.assertEqual(self.session.value['steps']['environment']['status'], 'completed')

    def test_distinct_successful_upgrade_image_is_a_candidate_and_the_old_image_remains_resumable(self):
        from customer_workflow import runner
        original = self.install_first()
        success = dict(self.session.value['steps']['environment'])
        candidate = {**RUNTIME, 'image_id': 'sha256:' + 'c' * 64}
        plan = self.plan(evalscope_install={'upgrade': True})
        upgraded = {**original, 'runtime': candidate, 'package': 'evalscope[perf]==1.2'}
        request = {'operation': 'evalscope_environment', 'install': plan.options, 'container': {}}
        response = {'status': 'completed', 'operation': request['operation'], 'inputs': request, 'result': upgraded}
        observations = {}
        with patch('customer_workflow.evaluation.probe.check'), patch.object(effects, 'call', return_value=(0, json.dumps(response))):
            runner.prepare_evaluators(self.session, self.task, observations, self.root, plan)
        self.assertEqual(observations, {})
        self.assertEqual(self.session.value['steps']['environment'], success)
        self.assertEqual(self.session.value['evalscope_environment'],
                         {'python': original['python'], 'runtime': RUNTIME, 'version': '1.2'})
        recorded = self.session.value['steps']['environment_upgrade']
        self.assertEqual(recorded['status'], 'blocked')
        self.assertEqual(recorded['candidate_runtime'], candidate)
        self.assertIn('新 run-id', recorded['diagnostic']['message'])
        self.assertEqual(json.loads(Path(recorded['receipt']['path']).read_text())['result'], upgraded)
        self.session = Session(self.root / 'runs', self.root / 'task.json', self.task, 'r', self.session.path)
        with patch('customer_workflow.evaluation.probe.check'), patch.object(effects, 'operation') as install:
            self.assertEqual(effects.evaluator(self.session, 'evalscope', self.root, self.plan()), original)
        install.assert_not_called()

    def test_quality_retest_inherits_backing_environment_when_version_changes(self):
        from importlib import import_module
        from coordination.runtime import sources
        quality = import_module('customer_workflow.quality.environment')
        cases = [({'evaluator': {'python': '/host/python', 'version': '1.0'}}, False),
                 ({'evaluators': {'evalscope': {'python': '/image/python', 'version': '1.0', 'runtime': RUNTIME}}}, True),
                 ({}, True)]
        for index, (context_fields, container) in enumerate(cases):
            root = self.root / ('quality-' + str(index))
            root.mkdir()
            def prepare(request, path):
                self.assertEqual('container' in request, container)
                if container:
                    self.assertEqual(request['container'], {})
                    self.assertNotIn('venv', request['install'])
                else:
                    self.assertTrue(Path(request['install']['venv']).is_relative_to(root / 'environments'))
                product = {'python': '/bound/python', 'versions': {'evalscope': '2.0'}}
                if container:
                    product['runtime'] = RUNTIME
                return quality.publish(path/'installation.json', {'status': 'completed', 'inputs': request, 'result': product})
            with self.subTest(index=index), patch.object(quality, 'prepare', side_effect=prepare):
                selected = quality.environment({}, context_fields, '2.0', root)
                self.assertEqual('runtime' in selected, container)
                receipt = sources.bound(sources.read(root / 'environment-selection.json'))
                self.assertEqual(receipt['inputs']['install']['version'], '2.0')
