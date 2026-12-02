"""验证调度能力按实际部署判定，以及 check 到 arm 的复核。"""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

TEST_ROOT = Path(__file__).resolve().parents[1]
ROOT = TEST_ROOT.parents[1] / 'skills/vllm-model-migration'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(TEST_ROOT))
sys.path.insert(0, str(ROOT / 'skills/vllm-migration-execute/skills/verify-agent/scripts'))
from customer_workflow.token_alignment import deployment
from worker_capture.session_fixture import deployment as fixture, isolated_bundle, public, write


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.command = ['python', '-m', 'vllm.entrypoints.openai.api_server', '--enforce-eager']
        self.request = {'service': {'ownership': 'owned', 'command': self.command, 'docker': {'mounts': []}},
                        'runtime': {'versions': {}}, 'npu': {'devices': [1]}}

    def test_all_versions_follow_parser_capabilities(self):
        for version in ('0.20.2+empty', '0.30.0', 'future.vendor'):
            self.request['runtime']['versions']['vllm'] = version
            for supported in (['--no-async-scheduling'], [], None):
                with self.subTest(version=version, options=supported):
                    self.command[:] = self.command[:4]
                    for _ in range(2):
                        deployment.prepare_capture(self.request, self.root, lambda: supported)
                    self.assertEqual(self.command.count('--no-async-scheduling'), int(bool(supported)))
                    self.assertIn('worker_capture', self.request)

    def test_explicit_sync_is_deduplicated_without_probing(self):
        self.command.extend(['--no_async_scheduling', '--no-async-scheduling'])
        lookup = Mock()
        deployment.prepare_capture(self.request, self.root, lookup)
        self.assertEqual(self.command.count('--no-async-scheduling'), 1)
        self.assertNotIn('--no_async_scheduling', self.command)
        lookup.assert_not_called()

    def test_observation_bound_to_image_and_python(self):
        image, executable = 'sha256:' + '3' * 64, '/app/python'
        self.request['runtime']['python'] = executable
        self.request['service']['docker']['image_id'] = image
        observation = {'image_id': image, 'python': executable, 'server_options': ['--no-async-scheduling']}
        for fields, expected in (({}, observation['server_options']), ({'image_id': 'other'}, None),
                                 ({'python': '/other/python'}, None), ({'server_options': None}, None)):
            reference = write(self.root / 'observation.json', {**observation, **fields})
            self.assertEqual(deployment.observed_options(self.request, reference), expected)
        reference = write(self.root / 'observation.json', observation)
        self.assertIsNone(deployment.observed_options({**self.request, 'build': {}}, reference))

    def test_explicit_async_does_not_probe_or_change_command(self):
        self.command.append('--async-scheduling')
        lookup = Mock()
        result = deployment.prepare_capture(self.request, self.root, lookup)
        self.assertIn('冲突', result)
        lookup.assert_not_called()
        self.assertNotIn('--no-async-scheduling', self.command)
        self.assertNotIn('worker_capture', self.request)


class ProbeTests(unittest.TestCase):
    def test_actual_cli_probe_and_unknown_are_distinct_from_unsupported(self):
        from verification.runtime.capture import scheduling_probe
        request = {'runtime': {'python': '/app/python', 'kind': 'docker', 'env': {}}}
        resource = {'kind': 'docker', 'identity': {'container_id': 'target'}}
        for output, status in (('VLLM_SERVER_ARGUMENTS=["--no-async-scheduling"]', 'supported'),
                               ('VLLM_SERVER_ARGUMENTS=["--model","--port"]', 'unsupported'),
                               ('', 'unknown'), ('VLLM_SERVER_ARGUMENTS={}', 'unknown')):
            with self.subTest(status=status), patch.object(scheduling_probe.execution, 'execute', return_value=output) as run:
                result = scheduling_probe.inspect_switch(request, resource, Path('/unused'))
                self.assertEqual(result['status'], status)
                self.assertIn('/app/python', run.call_args.args[0])
                self.assertIn('target', run.call_args.args[0])
                self.assertIn('VLLM_SERVER_ARGUMENTS=', run.call_args.args[1][-1])

    def test_core_hook_observes_after_initialization_without_async_queue_setup(self):
        from verification.runtime.capture.adapters.async_batch import engine
        class Core:
            def __init__(self, mode):
                self.async_scheduling = mode
        with patch.object(engine.state, 'ready') as ready, patch.object(engine, 'setup') as setup:
            engine.install(Core, asynchronous=False)
            Core(False)
            ready.assert_called_once_with('engine-scheduling', async_scheduling=False)
            setup.assert_not_called()


class LiveSchedulingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cli = isolated_bundle(self.root)
        self.source, self.runtime = fixture(self.root, 'http://localhost:1')
        self.check = dict(operation='check', profile='token_prediction', source=self.source)
        path = self.runtime / 'worker.json'
        write(path, {**json.loads(path.read_bytes()), 'mode': 'eager', 'token_prediction': True,
                     'use_async_scheduling': False})

    def test_public_preflight_is_lease_free_and_arm_rechecks(self):
        process, result = public(self.cli, self.root, self.check)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse((self.runtime / 'lease.json').exists())
        self.assertIs(result['engine']['async_scheduling'], False)
        self.assertIs(result['workers'][0]['use_async_scheduling'], False)
        _, begin = public(self.cli, self.root, dict(operation='begin', source=self.source, owner_pid=os.getpid()))
        path = self.runtime / 'engine-scheduling.json'
        current = json.loads(path.read_bytes())
        write(path, {**current, 'async_scheduling': True})
        arm = dict(operation='arm', source=begin['session'], trace_id='q1', sample_key='q1', native_id=1,
                   profile='token_prediction')
        process, _ = public(self.cli, self.root, arm)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn('True', process.stderr)
        self.assertFalse((self.runtime / 'active.json').exists())

    def test_reused_worker_pid_blocks_arm_after_successful_check(self):
        from verification.runtime.capture import service, session
        declared, handoff, preparation = service.deployment(self.source)
        pid = 123
        frozen = {'pid': pid, 'start_ticks': '10'}
        handoff['workers'] = {'listener_identities': [], 'listener_pids': [],
                              'npu_processes': [{'identity': frozen}]}
        target = self.root / 'inspection'

        def role_record(root, handoff, preparation, role, worker_roles):
            return json.loads((root / (role + '.json')).read_bytes())

        self.enterContext(patch.object(session, 'deployment', return_value=(declared, handoff, preparation)))
        self.enterContext(patch.object(service.carrier, 'validate'))
        self.enterContext(patch.object(service.inspection, 'same_owner', return_value=True))
        self.enterContext(patch.object(service.inspection, 'listener_owners', return_value=[]))
        self.enterContext(patch.object(service, 'verified_role', side_effect=role_record))
        self.enterContext(patch.object(service, 'verify_sources', return_value={}))
        identity = self.enterContext(patch.object(service.inspection, 'process_identity', return_value=frozen))
        code, evidence = session.run(self.check, target, 'test')
        self.assertEqual(code, 0, evidence)
        _, begin = session.run(dict(operation='begin', source=self.source, owner_pid=os.getpid()), target, 'test')
        identity.return_value = {**frozen, 'start_ticks': '20'}
        arm = dict(operation='arm', source=begin['session'], trace_id='q1', sample_key='q1', native_id=1,
                   profile='token_prediction')
        with self.assertRaisesRegex(ValueError, 'PID 启动身份变化'):
            session.run(arm, target, 'test')
        self.assertFalse((self.runtime / 'active.json').exists())

    def test_contradictory_single_worker_receipt_is_rejected(self):
        path = self.runtime / 'worker.json'
        write(path, {**json.loads(path.read_bytes()), 'synchronous': False})
        process, result = public(self.cli, self.root, self.check)
        self.assertEqual(process.returncode, 3)
        self.assertIn('同步 Eager', str(result))

    def test_each_tp_rank_must_confirm_false(self):
        from verification.runtime.capture.generation.token_prediction import check_scheduling
        engine = json.loads((self.runtime / 'engine.json').read_bytes())
        members = [dict(rank=rank, world_size=2, group_ranks=[0, 1], synchronous=True, mode='eager',
                        vocab_size=8, pid=10+rank, token_prediction=True, use_async_scheduling=False)
                   for rank in range(2)]
        ready = dict(engine_identity=engine, rank_workers=members, output_rank=0, vocab_size=8)
        self.assertEqual(len(check_scheduling(self.runtime, ready, 2)['workers']), 2)
        for value in (True, None, 0, 'False'):
            members[1]['use_async_scheduling'] = value
            with self.assertRaisesRegex(ValueError, 'rank 1'):
                check_scheduling(self.runtime, ready, 2)
        del members[1]['use_async_scheduling']
        with self.assertRaisesRegex(ValueError, '缺失'):
            check_scheduling(self.runtime, ready, 2)
        members.pop()
        with self.assertRaisesRegex(ValueError, '实际采集成员'):
            check_scheduling(self.runtime, ready, 2)

    def test_unknown_mode_and_stale_engine_are_rejected(self):
        path = self.runtime / 'engine-scheduling.json'
        record = json.loads(path.read_bytes())
        for delta, diagnostic in (({'async_scheduling': None}, 'None'), ({'pid': -200}, '身份')):
            write(path, {**record, **delta})
            process, result = public(self.cli, self.root, self.check)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn(diagnostic, process.stderr + str(result))
        path.unlink()
        process, result = public(self.cli, self.root, self.check)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn('引擎', process.stderr + str(result))
