"""采集目录已归档时，用合成部署回执走真实客户交付与发布。"""
from pathlib import Path
import shutil
import sys
import unittest

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
import test_container_registration_continuation as continuation
sys.path.insert(0, str(continuation.ROOT/'skills/vllm-migration-execute/skills/verify-agent/scripts'))
from coordination.runtime import sources
from customer_workflow.delivery import deliver
from customer_workflow.runner import guarded
from customer_workflow.state import Session
from verification.runtime.capture.launch import command as launch_command

IDENTITY = {'pid': 531, 'pgid': 531, 'start_ticks': '12345'}
PYTHON = '/container/bin/python3'
CONFIG = '/mounted/capture/attempt/msprobe.json'
BOOTSTRAP = '/mounted/capture/attempt/adapters/bootstrap.py'
CAPACITY = {'max_model_len': 9000, 'max_num_seqs': 4, 'kv_token_capacity': 9000, 'runtime_metrics_available': False}


class CaptureHandoffTests(unittest.TestCase):
    class Fixture(continuation.ContainerRegistrationContinuationTests):
        def bind_deployment(self, inputs):
            inputs['runtime']['python'] = PYTHON
            inputs['worker_capture'] = {'adapter': 'msprobe_pytorch_eager', 'output_root': str(self.base/'capture')}
            command = inputs['service']['command']
            command.extend(['--enforce-eager', '--tensor-parallel-size', '2'])
            if self.mode == 'cli':
                self.observed = [PYTHON, BOOTSTRAP, 'cli', *command[1:]]
            else:
                flags = ['-B'] if self.mode == 'module-B' else []
                options = ['--model', *command[2:]]
                command[:] = ['python', *flags, '-m', 'vllm.entrypoints.openai.api_server', *options]
                self.observed = [PYTHON, *flags, BOOTSTRAP, 'module', *options]
            if self.evidence == 'sync-switch':
                inputs['worker_capture']['probe_sync_scheduling'] = True
                self.observed.append('--no-async-scheduling')
            self.command = command
            self.handoff['workers'] = {'listener_identities': [IDENTITY]}
            self.archive_preparation()
            super().bind_deployment(inputs)

        def archive_preparation(self):
            config = self.write('capture/attempt/msprobe.json', {})
            script = config.parent / 'adapters/bootstrap.py'
            script.parent.mkdir()
            script.write_text('# synthetic bootstrap\n')
            preparation = {'status': 'prepared', 'requested_python': PYTHON,
                           'config': {**sources.ref(config), 'runtime_path': CONFIG},
                           'adapter_files': {'bootstrap.py': sources.ref(script)['sha256']}}
            if self.evidence == 'sync-switch':
                preparation['sync_switch'] = {'status': 'supported'}
            if self.evidence == 'missing-digest':
                preparation['adapter_files'].clear()
            if self.evidence == 'unavailable':
                preparation['status'] = 'unavailable'
            receipt = self.write('verify/worker-capture-preparation.json', preparation)
            if self.evidence != 'missing-receipt':
                self.handoff['worker_capture'] = {'status': preparation['status'], 'receipt': sources.ref(receipt)}
            if self.evidence == 'changed-receipt':
                receipt.write_text('{}')
            shutil.rmtree(self.base/'capture')

        def environment(self, argv):
            records = [{'identity': IDENTITY, 'argv': argv, 'environment': self.handoff['runtime']['env']}]
            paths = {str(path): {'is_dir': True} for path in (self.model_root, self.cann)}
            binding = {'schema_version': '1.0', 'deployment': self.migration['deployment'],
                       'processes': sources.ref(self.write('observed/api-environment.json', records)),
                       'path_checks': {'identity': IDENTITY, 'paths': paths}}
            return sources.ref(self.write('observed/runtime-environment.json', binding))

    def scenario(self, mode='module', evidence='prepared'):
        case = self.Fixture()
        self.addCleanup(case.doCleanups)
        case.mode, case.evidence = mode, evidence
        case.setUp()
        entry, _ = case.make_entry()
        task = {'model': {'path': str(case.model_root)}, 'accuracy': {'datasets': []}}
        session = Session(case.base/'run/customer-workflow', case.write('task.json', task), task, case.run_id)
        return case, session, entry

    def test_archived_capture_publishes_original_server_options(self):
        for mode in ('module', 'module-B', 'cli'):
            with self.subTest(mode=mode):
                case, session, entry = self.scenario(mode)
                self.assertFalse((case.base/'capture').exists())
                original = sources.bound(case.handoff['declared_request'])
                preparation = sources.bound(case.handoff['worker_capture']['receipt'])
                self.assertEqual(launch_command({**original, '_capture_preparation': preparation}), case.observed)
                result = deliver(session, entry, CAPACITY, case.environment(case.observed))
                self.assertEqual(sources.read(result['manifest'])['status'], 'ready')
                output = case.base/'run/deliverables'
                self.assertEqual({p.name for p in output.iterdir()},
                                 {'benchmark_plan.json', 'accuracy_plan.json', 'deployment.json'})
                self.assertEqual(sources.read(output/'deployment.json')['server'], {
                    'model_path': str(case.model_root), 'host': '127.0.0.1', 'port': 18000,
                    'served_model_name': 'synthetic', 'enforce_eager': True, 'tensor_parallel_size': '2'})

    def test_probed_switch_survives_wrapped_launch_and_three_file_export(self):
        case, session, entry = self.scenario(evidence='sync-switch')
        self.assertNotIn('--no-async-scheduling', case.command)
        original = sources.bound(case.handoff['declared_request'])
        preparation = sources.bound(case.handoff['worker_capture']['receipt'])
        self.assertEqual(launch_command({**original, '_capture_preparation': preparation}), case.observed)
        result = deliver(session, entry, CAPACITY, case.environment(case.observed))
        self.assertEqual(sources.read(result['manifest'])['status'], 'ready')
        config = sources.read(case.base/'run/deliverables/deployment.json')
        self.assertIs(config['server']['no_async_scheduling'], True)

    def assert_blocked(self, case, session, entry, argv):
        result = guarded(session, 'delivery', lambda: deliver(session, entry, CAPACITY, case.environment(argv)))
        self.assertIsNone(result)
        step = session.value['steps']['delivery']
        self.assertEqual(step['status'], 'blocked')
        self.assertRegex(step['diagnostic']['message'], 'argv|SHA256|采集准备')
        self.assertFalse((case.base/'run/deliverables').exists())

    def test_unexplained_changes_block_publication(self):
        case, session, entry = self.scenario('module-B')
        python, flag, bootstrap, method, *options = case.observed
        variants = {'python': ['other-python', flag, bootstrap, method, *options],
                    'flag': [python, bootstrap, method, *options],
                    'script': [python, flag, '/other/adapters/bootstrap.py', method, *options],
                    'mode': [python, flag, bootstrap, 'cli', *options],
                    'extra': [*case.observed, '--extra'], 'missing': case.observed[:-2],
                    'value': [*case.observed[:-1], '1']}
        for name, argv in variants.items():
            with self.subTest(name=name):
                self.assert_blocked(case, session, entry, argv)

    def test_unbound_or_incomplete_preparation_blocks_wrapped_launch(self):
        for evidence in ('missing-receipt', 'changed-receipt', 'missing-digest', 'unavailable'):
            with self.subTest(evidence=evidence):
                case, session, entry = self.scenario(evidence=evidence)
                self.assert_blocked(case, session, entry, case.observed)

    def test_direct_command_needs_no_preparation_evidence(self):
        for evidence in ('unavailable', 'changed-receipt'):
            with self.subTest(evidence=evidence):
                case, session, entry = self.scenario(evidence=evidence)
                result = deliver(session, entry, CAPACITY, case.environment(case.command))
                self.assertEqual(sources.read(result['manifest'])['status'], 'ready')

    def test_native_graph_launch_appends_its_config_without_mutating_declaration(self):
        original = ['python', '-u', '-m', 'vllm.entrypoints.openai.api_server', '--model', '/model']
        request = {'runtime': {'python': PYTHON}, 'service': {'command': original.copy()},
                   '_capture_preparation': {'status': 'prepared', 'config': {'runtime_path': CONFIG},
                                            'graph': {'native': True}}}
        self.assertEqual(launch_command(request), [PYTHON, '-u', BOOTSTRAP, 'module', '--model', '/model',
                                                   '--additional-config.dump_config_path', CONFIG])
        self.assertEqual(request['service']['command'], original)
