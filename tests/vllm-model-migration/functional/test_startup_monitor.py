"""自有 Docker 服务启动失败应在容器仍存活时结束等待。"""
import json
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'skills/vllm-migration-execute/skills/verify-agent/scripts')]

from verification.runtime import carrier, docker


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.attempt = Path(folder.name)
        self.elapsed = 0
        self.clock = SimpleNamespace(monotonic=lambda: self.elapsed, sleep=self.advance)
        self.identity = {'container_id': 'container', 'image_id': 'image', 'started_at': 'start'}
        self.resource = {'kind': 'docker', 'ownership': 'owned', 'identity': self.identity, 'nonce': 'this-run'}
        self.request = {'model': {'name': 'model', 'runtime_root': '/model'}, 'runtime': {'env': {}, 'python': '/python'},
                        'service': {'command': ['/python', '-m', 'vllm.entrypoints.openai.api_server'],
                                    'timeout_seconds': 20, 'endpoint': 'http://127.0.0.1:8000'}}
        self.ready = {'data': [{'id': 'model', 'root': '/model'}]}
        self.status = Mock(return_value={'state': 'running'})
        self.http = self.enterContext(patch.object(carrier, 'exchange', side_effect=ConnectionRefusedError()))
        self.enterContext(patch.object(carrier, 'time', self.clock))
        self.enterContext(patch.object(carrier.allocation, 'before_start'))
        self.inspect = self.enterContext(patch.object(docker, 'inspect', return_value={
            **self.identity, 'network': 'host', 'running': True}))
        self.enterContext(patch.object(docker, 'run', side_effect=self.docker_cli))

    def advance(self, seconds):
        self.elapsed += seconds

    def docker_cli(self, argv, log_base, **kwargs):
        if '-d' in argv:
            return ''
        return json.dumps(self.status())

    def launch(self):
        return carrier.launch(self.request, self.resource, self.attempt)

    def test_container_running_service_exited(self):
        self.status.side_effect = [{'state': 'running'}, {'state': 'exited', 'returncode': 2}]
        with self.assertRaisesRegex(RuntimeError, '退出码 2'):
            self.launch()
        self.assertEqual(self.http.call_count, 1)
        self.assertLess(self.elapsed, 3)


    def test_cold_start_can_use_full_service_budget(self):
        self.http.side_effect = lambda *args: (self.ready, 0) if self.elapsed == 19 else self.refuse()
        self.assertEqual(self.launch(), self.ready)
        self.assertEqual(self.http.call_count, 20)

    def refuse(self):
        raise ConnectionRefusedError()

    def test_running_until_deadline_is_readiness_timeout(self):
        with self.assertRaisesRegex(TimeoutError, '服务就绪超时'):
            self.launch()
        self.assertEqual(self.elapsed, 20)

    def test_exit_zero_before_ready_is_failure(self):
        self.status.return_value = {'state': 'exited', 'returncode': 0}
        with self.assertRaisesRegex(RuntimeError, '退出码 0'):
            self.launch()
        self.http.assert_not_called()

    def test_signal_is_preserved(self):
        self.status.return_value = {'state': 'exited', 'returncode': -9}
        with self.assertRaisesRegex(RuntimeError, '信号 9') as failure:
            self.launch()
        self.assertEqual(failure.exception.diagnostic['service_startup']['signal'], 9)

    def test_missing_initial_file_can_appear(self):
        self.status.side_effect = [{'state': 'pending'}, {'state': 'starting'}, {'state': 'running'}]
        self.http.side_effect = None
        self.http.return_value = self.ready, 0
        self.assertEqual(self.launch(), self.ready)
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(self.status.call_count, 3)

    def test_missing_file_obeys_monitor_deadline(self):
        self.status.return_value = {'state': 'pending'}
        with self.assertRaisesRegex(RuntimeError, '未建立'):
            self.launch()
        self.assertEqual(self.elapsed, 10)
        self.http.assert_not_called()

    def test_short_request_caps_initial_handshake(self):
        self.request['service']['timeout_seconds'] = 1
        self.status.return_value = {'state': 'pending'}
        with self.assertRaisesRegex(RuntimeError, '未建立'):
            self.launch()
        self.assertEqual(self.elapsed, 1)

    def test_lost_wrapper_has_no_invented_exit_code(self):
        self.status.return_value = {'state': 'lost'}
        with self.assertRaisesRegex(RuntimeError, '退出码未知') as failure:
            self.launch()
        self.assertNotIn('exit_code', failure.exception.diagnostic['service_startup'])
        self.http.assert_not_called()

    def test_invalid_exit_record_preserves_monitor_error(self):
        self.status.return_value = {'state': 'exited'}
        with self.assertRaisesRegex(RuntimeError, '监控记录无效'):
            self.launch()
        self.http.assert_not_called()

    def test_model_identity_still_checked_on_http_success(self):
        self.http.side_effect = None
        self.http.return_value = {'data': [{'id': 'other', 'root': '/model'}]}, 0
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.launch()

    def test_container_failure_precedes_monitor(self):
        self.inspect.return_value['running'] = False
        with self.assertRaisesRegex(ValueError, '容器未运行'):
            self.launch()
        self.status.assert_not_called()

    def test_borrowed_docker_and_native_process_use_their_existing_checks(self):
        for kind, ownership in [('docker', 'borrowed'), ('process', 'owned')]:
            with self.subTest(kind=kind):
                attempt = self.attempt / kind
                attempt.mkdir()
                self.resource.update(kind=kind, ownership=ownership)
                self.http.side_effect = None
                self.http.return_value = self.ready, 0
                with patch.object(carrier.process, 'assert_identity') as identity:
                    self.assertEqual(carrier.wait_ready(self.request, self.resource, attempt), self.ready)
                    self.assertEqual(identity.called, kind == 'process')
                self.status.assert_not_called()

    def run_service_stage(self, logs):
        from verification import runner
        self.enterContext(patch.object(runner, 'collect', return_value={'errors': [], 'model': {'architectures': []}}))
        self.enterContext(patch.object(carrier, 'prepare', return_value=self.resource))
        self.enterContext(patch.object(carrier, 'resolve_devices', side_effect=lambda req, *_: req))
        self.enterContext(patch.object(runner.debug_tools, 'prepare'))
        self.enterContext(patch.object(carrier, 'inspect_runtime', return_value={}))
        self.enterContext(patch.object(carrier, 'check_registration', return_value={}))
        self.enterContext(patch.object(carrier, 'service_logs', side_effect=logs))
        self.stop = self.enterContext(patch.object(carrier, 'stop', return_value={'state': 'stopped'}))
        code, result = runner.run(self.request, self.attempt, 'run-id')
        self.assertEqual(code, 1)
        self.assertEqual(result['status'], 'failed')
        self.assertFalse(result['success'])
        self.stop.assert_called_once()
        ledger = {step['step']: step for step in result['detailed_report']['ledger']}
        self.assertEqual(ledger['service']['status'], 'failed')
        self.assertEqual(ledger['cases']['status'], 'blocked')
        saved = json.loads(Path(result['report_path']).read_text())
        self.assertEqual(ledger['service']['diagnostic'], saved['diagnostic'])
        return saved

    def test_engine_init_failure_report_contains_log_and_original_exit(self):
        self.status.return_value = {'state': 'exited', 'returncode': 1}
        text = 'old line\n' * 20 + 'x' * 2200 + '\nAuthorization: Bearer private\nHCCL initialization failed\n'
        report = self.run_service_stage(lambda *_: text)
        info = report['diagnostic']['service_startup']
        self.assertEqual(info['exit_code'], 1)
        self.assertIn('HCCL initialization failed', info['log_tail'])
        self.assertNotIn('private', info['log_tail'])
        self.assertNotIn('old line', info['log_tail'])
        self.assertLessEqual(len(info['log_tail']), 2048)
        self.assertEqual(Path(info['log_path']).read_text(), text)
        self.http.assert_not_called()

    def test_log_read_failure_preserves_exit_code_and_cleanup(self):
        self.status.return_value = {'state': 'exited', 'returncode': 2}
        report = self.run_service_stage(OSError('cannot read service log'))
        info = report['diagnostic']['service_startup']
        self.assertEqual(info['exit_code'], 2)
        self.assertNotIn('log_path', info)
        self.assertIn('cannot read service log', report['detailed_report']['log_capture_error'])

    def test_cancel_during_monitor_keeps_cancel_and_cleanup(self):
        self.status.side_effect = KeyboardInterrupt()
        report = self.run_service_stage(lambda *_: 'starting')
        self.assertEqual(report['diagnostic']['type'], 'KeyboardInterrupt')
        self.assertNotIn('service_startup', report['diagnostic'])


class ContainerMonitorTests(unittest.TestCase):
    def setUp(self):
        from verification.runtime import startup
        self.monitor = startup
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'log.status.json'
        self.log = self.root / 'log'

    def supervise(self, argv):
        # macOS 上仅替换容器 Linux /proc 身份，子命令、日志和状态文件均实际执行。
        with patch.object(self.monitor, 'process_stamp', return_value=123):
            return self.monitor.supervise(self.path, 'current', self.log, argv)

    def test_real_cli_argparse_failure(self):
        code = self.supervise([sys.executable, '-c', 'import argparse; argparse.ArgumentParser().parse_args()',
                               '--disable-log-requests'])
        self.assertEqual(code, 2)
        observed = self.monitor.observe(self.path, 'current')
        self.assertEqual(observed['state'], 'exited')
        self.assertEqual(observed['returncode'], code)
        self.assertIn('unrecognized arguments: --disable-log-requests', self.log.read_text())

    def test_launch_and_probe_execute_the_same_nonce_bound_protocol(self):
        nonce = uuid.uuid4().hex
        path = Path('/tmp', f'vllm-verify-{nonce}.log')
        self.addCleanup(path.unlink, missing_ok=True)
        self.addCleanup(Path(str(path) + '.status.json').unlink, missing_ok=True)
        resource = {'identity': {'container_id': 'test-cid'}, 'nonce': nonce}
        request = {'runtime': {'env': {}, 'python': sys.executable}, 'service': {
            'command': [sys.executable, '-c', 'import sys; print(sys.argv[1]); sys.exit(2)', 'contains spaces']}}

        def local_exec(argv, log_base, **kwargs):
            self.assertEqual(argv[:2], ['docker', 'exec'])
            target = argv[argv.index('test-cid') + 1:]
            result = subprocess.run(target, capture_output=True, text=True, timeout=5)
            if '-d' in argv:
                self.assertEqual(result.returncode, 2, result.stderr)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

        with patch.object(docker, 'run', side_effect=local_exec):
            docker.launch(request, resource, self.root)
            with self.assertRaisesRegex(docker.StartupFailure, '退出码 2'):
                docker.startup_state(request, resource, self.root, timeout=3)
        self.assertEqual(path.read_text().strip(), 'contains spaces')

    def test_command_cannot_start(self):
        self.assertNotEqual(self.supervise([str(self.root / 'missing')]), 0)
        observed = self.monitor.observe(self.path, 'current')
        self.assertEqual(observed['state'], 'launch_error')
        self.assertIn('missing', observed['reason'])

    def test_child_signal_not_collapsed_to_an_exit_code(self):
        code = self.supervise([sys.executable, '-c', 'import os, signal; os.kill(os.getpid(), signal.SIGTERM)'])
        self.assertEqual(code, 143)
        self.assertEqual(self.monitor.observe(self.path, 'current')['returncode'], -15)

    def test_pid_reuse_and_zombie_do_not_count_as_live(self):
        record = {'nonce': 'current', 'state': 'running', 'pid': 42, 'start_ticks': 123}
        self.monitor.publish(self.path, record)
        for state, ticks, expected in [('S', 123, 'running'), ('S', 456, 'lost'), ('Z', 123, 'lost')]:
            with self.subTest(state=state, ticks=ticks):
                stat = f"42 (worker (fake)) {state} " + '0 ' * 18 + str(ticks)
                with patch.object(Path, 'read_bytes', return_value=stat.encode()):
                    self.assertEqual(self.monitor.observe(self.path, 'current')['state'], expected)
        with self.assertRaisesRegex(ValueError, '身份不匹配'):
            self.monitor.observe(self.path, 'other')

    def test_atomic_exit_published_during_liveness_probe_wins(self):
        record = {'nonce': 'current', 'state': 'running', 'pid': 7, 'start_ticks': 123}
        self.monitor.publish(self.path, record)
        def exit_between_reads(pid):
            self.monitor.publish(self.path, dict(record, state='exited', returncode=7))
        with patch.object(self.monitor, 'process_stamp', side_effect=exit_between_reads):
            self.assertEqual(self.monitor.observe(self.path, 'current')['returncode'], 7)
