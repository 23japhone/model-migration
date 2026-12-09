"""独立评测容器的构建、命令边界及生命周期。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_customer_contract import SCRIPTS

PREPARE = SCRIPTS.parent / 'skills/vllm-migration-prepare/scripts'
sys.path.insert(0, str(PREPARE))
IMAGE_ID = 'sha256:' + 'b' * 64
RUNTIME = {'kind': 'docker', 'image_id': IMAGE_ID, 'platform': 'linux/arm64'}


class DockerRuntimeTests(unittest.TestCase):
    def test_image_build_replays_original_script_and_emits_immutable_identity(self):
        from customer_assets import evaluator
        with tempfile.TemporaryDirectory() as root:
            attempt = Path(root).resolve()
            options = {'venv': '/custom/venv', 'version': '1.2.3', 'upgrade': True}
            def docker_call(cmd, timeout):
                output = ''
                if cmd[1] == 'build':
                    context = Path(cmd[-1])
                    self.assertEqual((context / 'install_evalscope.py').read_bytes(), (SCRIPTS / 'install_evalscope.py').read_bytes())
                    self.assertEqual(json.loads((context / 'options.json').read_text())['version'], '1.2.3')
                    self.assertIn('BASE_IMAGE=python:3.12-slim-bookworm', cmd)
                    self.assertIn('--no-cache', cmd)
                    Path(cmd[cmd.index('--iidfile') + 1]).write_text(IMAGE_ID)
                elif cmd[1:3] == ['image', 'inspect']:
                    self.assertEqual(cmd[-1], IMAGE_ID)
                    self.assertIn('--format', cmd)
                    output = json.dumps({'Id': IMAGE_ID, 'Os': 'linux', 'Architecture': 'arm64'})
                elif cmd[1] == 'run':
                    self.assertIn(IMAGE_ID, cmd)
                    installed = {'status': 'success', 'python': '/custom/venv/bin/python',
                        'venv': '/custom/venv', 'evalscope_executable': '/custom/venv/bin/evalscope',
                        'package': 'evalscope[perf]==1.2.3', 'evalscope_version': '1.2.3'}
                    output = json.dumps({'installer_stdout': json.dumps(installed),
                        'image_path': '/usr/local/bin:/usr/bin:/bin'})
                else:
                    self.fail(cmd)
                return subprocess.CompletedProcess(cmd, 0, output, '')
            with patch('customer_assets.environment.call', side_effect=docker_call):
                result = evaluator.install({'container': {}, 'install': options}, attempt)
            self.assertEqual(result['runtime'], RUNTIME)
            self.assertEqual(result['performance_handoff']['runtime'], RUNTIME)
            self.assertEqual(result['performance_handoff']['env']['PATH'], '/custom/venv/bin:/usr/local/bin:/usr/bin:/bin')
            self.assertEqual(result['versions'], {'evalscope': '1.2.3'})

    def test_local_job_and_isolated_docker_flags(self):
        from evalscope_container import job, launch_args
        argv = ['/opt/venv/bin/python', '-c', 'pass']
        with job(None, argv) as cmd:
            self.assertEqual(cmd, argv)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            model = root / 'a,b model'
            model.mkdir()
            cmd = launch_args(RUNTIME, argv, read=[model], write=[root], cwd=root,
                              env={'HF_HUB_OFFLINE': '1', 'PATH': '/opt/venv/bin:/bin'})
            self.assertEqual(cmd[-2:], argv[1:])
            self.assertLess(cmd.index('--entrypoint'), cmd.index(IMAGE_ID))
            self.assertIn(argv[0], cmd)
            self.assertIn('--rm', cmd)
            self.assertIn('--network=host', cmd)
            self.assertIn('--runtime=runc', cmd)
            self.assertIn('--pull=never', cmd)
            self.assertNotIn('/var/run/docker.sock', str(cmd))
            self.assertIn('HF_HUB_OFFLINE=1', cmd)
            self.assertTrue(any(str(model) in part and 'readonly' in part for part in cmd))
            self.assertTrue(any(str(SCRIPTS.parent) in part and 'readonly' in part for part in cmd))

    def test_bad_runtime_and_sensitive_mounts_refused(self):
        from evalscope_container import launch_args, validate
        for bad in ({}, {**RUNTIME, 'image_id': 'latest'}, {**RUNTIME, 'kind': 'host'},
                    {**RUNTIME, 'platform': 'darwin/arm64'}, {**RUNTIME, 'extra': 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad)
        for value in ('/', '/dev', '/var/run/docker.sock', '/usr/bin', str(SCRIPTS)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                launch_args(RUNTIME, ['python'], write=[value])

    def test_explicit_cache_only_and_official_snapshot_blob_mount(self):
        from evalscope_container import launch_args
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp).resolve() / 'models--example--model'
            snapshot = repo / 'snapshots' / ('a' * 40)
            snapshot.mkdir(parents=True)
            blob = repo / 'blobs' / ('f' * 64)
            blob.parent.mkdir()
            blob.write_text('tokenizer')
            (snapshot / 'tokenizer.json').symlink_to(Path('../..') / 'blobs' / blob.name)
            cache = repo.parent / 'work'
            cache.mkdir()
            argv = launch_args(RUNTIME, ['python'], read=[snapshot], write=[cache],
                               env={'VLLM_MIGRATION_TASK_ASSETS': str(cache), 'PYTHONPATH': '/host/packages'})
            self.assertIn('VLLM_MIGRATION_TASK_ASSETS=' + str(cache), argv)
            self.assertNotIn('PYTHONPATH=/host/packages', argv)
            ro = [part for part in argv if 'readonly' in part]
            self.assertTrue(any(str(snapshot) in item for item in ro))
            self.assertTrue(any(str(blob.parent) in item for item in ro))
            self.assertFalse(any('src=' + str(repo) + ',' in item for item in ro))

    def test_timeout_removes_only_owned_container(self):
        from evalscope_container import job
        cid = 'f' * 64
        timeout = subprocess.TimeoutExpired('docker', 30)
        with patch('evalscope_container.run.cleanup', return_value='') as clean:
            with self.assertRaises(subprocess.TimeoutExpired):
                with job(RUNTIME, ['sleep', '999']) as cmd:
                    cidfile = Path(cmd[cmd.index('--cidfile') + 1])
                    cidfile.write_text(cid)
                    raise timeout
            clean.assert_called_once_with(['docker', 'rm', '--force', cid])
            self.assertFalse(cidfile.parent.exists())
        with patch('evalscope_container.run.cleanup', side_effect=[cid, '']) as clean:
            with self.assertRaises(KeyboardInterrupt):
                with job(RUNTIME, ['sleep', '999']) as cmd:
                    label = cmd[cmd.index('--label') + 1]
                    raise KeyboardInterrupt
            self.assertEqual(clean.call_args_list[0].args[0][-1], 'label=' + label)
            self.assertEqual(clean.call_args_list[1].args[0], ['docker', 'rm', '--force', cid])

    def test_public_preview_uses_image_paths_and_needs_no_docker(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            for flags in ({'dry_run': True}, {'help': True}, {'help': True, 'dry_run': True}):
                with self.subTest(flags=flags):
                    options = {'python': '/image-only/bin/python', 'venv': '/image-only/env', 'version': '1.2', **flags}
                    request = {'operation': 'evalscope_environment', 'install': options, 'container': {}}
                    source = root / 'request.json'
                    source.write_text(json.dumps(request))
                    cmd = [sys.executable, '-B', str(PREPARE / 'customer.py'), '--request', str(source),
                           '--work-root', str(root / 'runs'), '--run-id', 'docker-preview']
                    completed = subprocess.run(cmd, capture_output=True, text=True, check=True)
                    result = json.loads(completed.stdout)['result']
                    self.assertEqual(result['status'], 'not_run')
                    if flags.get('help'):
                        self.assertIn('--venv', result['help'])
                    else:
                        self.assertEqual(result['plan']['command'][-1], 'evalscope[perf]==1.2')
                        self.assertEqual(result['plan']['python'], '/image-only/env/bin/python')

    def test_no_mount_can_shadow_frozen_interpreter(self):
        from evalscope_container import launch_args
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp).resolve() / 'venv'
            path.mkdir()
            with self.assertRaisesRegex(ValueError, '解释器|入口'):
                launch_args(RUNTIME, [str(path / 'bin/python')], read=[path])

    def test_duplicate_nested_writable_mounts_collapse(self):
        from evalscope_container import launch_args
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            child = root / 'stage'
            child.mkdir()
            cmd = launch_args(RUNTIME, ['python'], write=[root, child, root], cwd=child)
            self.assertEqual(sum('src=' + str(root) + ',' in arg for arg in cmd), 1)
            self.assertFalse(any('src=' + str(child) + ',' in arg for arg in cmd))

    def test_trusted_wheelhouse_selects_exact_wheel_without_network_lookup(self):
        from evalscope_container.image_setup import torch_wheel
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wheelhouse = root / 'wheels'
            wheelhouse.mkdir()
            expected = wheelhouse / 'torch-2.0+cpu-cp312-cp312-manylinux_2_28_aarch64.whl'
            expected.touch()
            (wheelhouse / 'jinja2-3.0-py3-none-any.whl').touch()
            with patch('subprocess.run') as runner:
                self.assertEqual(torch_wheel(['pip'], wheelhouse, root), expected)
                runner.assert_not_called()
                (wheelhouse / 'torch-2.1+cpu-cp312-cp312-manylinux_2_28_aarch64.whl').touch()
                with self.assertRaisesRegex(ValueError, '唯一'):
                    torch_wheel(['pip'], wheelhouse, root)
                runner.assert_not_called()

    def test_default_download_gets_just_torch_from_official_cpu_index(self):
        from evalscope_container.image_setup import torch_wheel
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def download(argv, check):
                self.assertTrue(check)
                self.assertIn('--no-deps', argv)
                self.assertIn('https://download.pytorch.org/whl/cpu', argv)
                (root / 'torch-cpu.whl').touch()
            with patch('subprocess.run', side_effect=download):
                self.assertEqual(torch_wheel(['pip'], root / 'no-local-wheels', root), root / 'torch-cpu.whl')

    def test_cancellation_keeps_status_when_docker_cleanup_is_unavailable(self):
        from evalscope_container import job
        with patch('evalscope_container.run.cleanup', side_effect=RuntimeError('daemon unavailable')):
            with self.assertRaisesRegex(KeyboardInterrupt, 'daemon unavailable'):
                with job(RUNTIME, ['python']) as command:
                    self.assertIn('--cidfile', command)
                    raise KeyboardInterrupt('cancelled')

    def test_work_directory_alone_is_available_read_only(self):
        from evalscope_container import launch_args
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            argv = launch_args(RUNTIME, ['python'], cwd=directory)
            self.assertIn('type=bind,src=' + str(directory) + ',dst=' + str(directory) + ',readonly', argv)
            self.assertEqual(argv[argv.index('--workdir') + 1], str(directory))

    def test_group_only_model_access_uses_host_supplementary_groups(self):
        from evalscope_container import launch_args
        with patch('os.getgid', return_value=20), patch('os.getgroups', return_value=[21, 20, 30, 21]):
            cmd = launch_args(RUNTIME, ['python'])
        groups = [cmd[index + 1] for index, option in enumerate(cmd) if option == '--group-add']
        self.assertEqual(groups, ['21', '30'])
