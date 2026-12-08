"""固定评测镜像仅取得原生评测所需的输入、输出与缓存。"""
from contextlib import contextmanager, nullcontext, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
VERIFY = SKILL / 'skills/vllm-precision-align/skills/verify-agent-plus'
sys.path[:0] = [str(VERIFY / 'scripts'), str(VERIFY.parent.parent / 'scripts')]
from precision import contract, preflight
from precision.evidence import load, sha256, write
from precision.quality import run as quality
from precision.runtime.evalscope import adapter

IMAGE = {'kind': 'docker', 'image_id': 'sha256:' + 'a' * 64, 'platform': 'linux/arm64'}


class ContainerPrecision(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.request = load(VERIFY / 'assets/request.example.json')
        self.ev = self.request['evaluator']
        self.ev.update(runtime=IMAGE, python='/opt/evalscope/bin/python')
        self.data = self.root / 'data'
        self.data.mkdir()
        manifest = self.root / 'data.json'
        write(manifest, {'asset': {'path': str(self.data)}})
        self.request['dataset'] = {'path': str(manifest), 'sha256': sha256(manifest)}
        config = self.root / 'source.json'
        write(config, {})
        self.ev['config'] = {'path': str(config), 'sha256': sha256(config)}
        self.model = self.root / 'model'
        self.model.mkdir()
        deployment = self.root / 'gpu-deployment.json'
        write(deployment, {'schema_version': '1.0', 'format': 'gpu-baseline-service-v1',
                           'handoff': {'model': {'root': str(self.model)}, 'endpoint': 'http://127.0.0.1:8000',
                                       'final_service': {'state': 'retained'}, 'workers': {'gpu_processes': [7]}}})
        self.request['deployment'] = {'path': str(deployment), 'sha256': sha256(deployment)}
        self.values = {'asset': {'path': str(self.data)}, 'handoff': {'model': {'root': str(self.model)}},
                       'identity': {}, 'service_snapshot': {}}
        self.attempt = self.root / 'attempt'
        self.attempt.mkdir()
        self.calls = []

    @contextmanager
    def job(self, runtime, argv, *, read=(), write=(), **kwargs):
        self.assertEqual(runtime, IMAGE)
        self.calls.append((argv, set(map(Path, read)), set(map(Path, write))))
        yield ['mock-docker', *argv]

    def test_public_measurement_accepts_only_evalscope_pinned_runtime(self):
        contract.validate(self.request, 'run')
        self.ev['runtime'] = None
        with self.assertRaises(ValueError):
            contract.validate(self.request, 'run')
        self.ev.update(runtime=IMAGE, backend='aisbench')
        with self.assertRaisesRegex(ValueError, 'EvalScope'):
            contract.validate(self.request, 'run')

    def test_preflight_in_image_can_reread_manifest_config_model_and_data(self):
        from precision.runtime.evalscope import jobs

        def launch(argv, folder, timeout, check):
            self.assertEqual(argv[0], 'mock-docker')
            write(argv[-1], {'status': 'completed'})
            return {'returncode': 0}

        with patch.object(jobs, 'job', self.job), patch.object(preflight, 'execute', launch):
            self.assertEqual(preflight.check(self.request, self.values, self.attempt)['status'], 'completed')
        _, reads, writes = self.calls[0]
        self.assertTrue({Path(self.ev['config']['path']), Path(self.request['dataset']['path']),
                         self.data, self.model} <= reads)
        self.assertEqual(writes, {self.attempt / 'data-preflight'})

    def test_ordinary_run_forwards_to_host_recorder_with_only_native_output_writable(self):
        from precision.runtime.evalscope import jobs
        root = self.attempt / 'tasks/test'
        config = self.attempt / 'frozen-test.json'
        write(config, {'dataset_args': {'benchmark': {'local_path': str(self.data)}}})
        task = {'config': str(config), 'output_root': str(root), 'dataset': 'test', 'endpoint': 'http://server:8000'}
        with patch.object(jobs, 'job', self.job), patch.object(adapter, 'run_process', return_value={'returncode': 0}), \
                patch.object(adapter, 'recording', return_value=nullcontext('http://127.0.0.1:3555')) as record:
            adapter.execute(self.request, task, self.attempt)
        record.assert_called_once()
        execution = root / 'execution.json'
        self.assertEqual(load(execution)['api_url'], 'http://127.0.0.1:3555/v1')
        _, reads, writes = self.calls[0]
        self.assertEqual(reads, {self.data, self.model, execution})
        self.assertEqual(writes, {root / 'evalscope', self.attempt / 'dataset-cache'})

    def test_history_verifies_both_yaml_and_the_parsed_image_snapshot_offline(self):
        from precision.quality.history import original_config
        from precision.runtime.evalscope.probe import archive_config
        source = self.root / 'config.yaml'
        source.write_text('answer: 42\n')
        self.ev['config'] = {'path': str(source), 'sha256': sha256(source)}
        files = archive_config(source, {'answer': 42}, self.ev, self.attempt)
        original = {'report_path': str(self.attempt / 'report.json')}
        with patch('precision.quality.history.load_config', side_effect=AssertionError('host YAML parser')):
            self.assertEqual(original_config(original, files), {'answer': 42})
            (self.attempt / 'parsed-source-config.json').write_text('{}')
            with self.assertRaises(ValueError):
                original_config(original, files)

    def test_quality_graph_binds_the_actual_recorder_to_the_generated_command(self):
        from precision.quality import graph
        tasks = [{'endpoint': 'http://127.0.0.1:8000', 'graph_scope': {'requested_mode': 'FULL'}}]
        effective = {'api_url': 'http://127.0.0.1:8000/v1', 'collect_perf': False, 'debug': False}
        write(self.attempt / 'effective-config.json', effective)
        def observe(measurement, attempt, path):
            return ['run', str(path), 'graph']
        argv = graph.run(self.request, self.attempt, tasks, observe)
        files = graph.execution_files(self.attempt, tasks)
        self.assertEqual(graph.execution_suffix(self.attempt, files, effective, tasks), argv)
        files.clear()
        with self.assertRaisesRegex(ValueError, '摘要'):
            graph.execution_suffix(self.attempt, files, effective, tasks)

    def test_quality_run_keeps_dataset_readonly_and_output_outside_frozen_configuration(self):
        from precision.runtime.evalscope import jobs
        config = self.attempt / 'effective-config.json'
        write(config, {})
        with patch.object(jobs, 'job', self.job), patch.object(quality, 'execute') as launch:
            quality.run_native(self.request, self.attempt)
        self.assertEqual(launch.call_args.args[0][0], 'mock-docker')
        _, reads, writes = self.calls[0]
        self.assertIn(config, reads)
        self.assertIn(self.data, reads)
        self.assertEqual(writes, {self.attempt / 'scope/evalscope', self.attempt / 'dataset-cache'})

    def test_public_metadata_catalog_selects_image_without_local_dataset_or_evalscope(self):
        from precision.runtime.evalscope import jobs
        spec = importlib.util.spec_from_file_location('public_catalog', VERIFY / 'scripts/catalog.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        request = {'runtime': IMAGE, 'evaluator_python': self.ev['python'], 'metadata_only': True,
                   'dataset': {'path': str(self.root / 'missing'), 'name': 'example'}, 'model_path': str(self.model)}
        source = self.root / 'catalog-request.json'
        write(source, request)

        def launch(argv, folder, timeout):
            self.assertEqual(argv[0], 'mock-docker')
            self.assertEqual(argv[-3], 'catalog-missing-data')
            write(argv[-1], {'inputs': request, 'next_action': 'agent_resolve_official_dataset_source'})
            return {'returncode': 0}

        args = ['catalog.py', '--request', str(source), '--work-root', str(self.attempt), '--run-id', 'catalog']
        with patch.object(jobs, 'job', self.job), patch.object(jobs, 'execute', launch), patch.object(sys, 'argv', args):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(module.main(), 0)
            result = json.loads(out.getvalue())
            self.assertEqual(result['result']['inputs']['runtime'], IMAGE)
        _, reads, writes = self.calls[0]
        self.assertNotIn(self.root / 'missing', reads)
        self.assertIn(self.model, reads)
        self.assertEqual(writes, {Path(result['manifest']).parent})

    def test_first_catalog_rejects_an_image_only_model_before_reading_local_data(self):
        from precision.runtime.evalscope import jobs
        request = {'dataset': {'path': str(self.data)}, 'model_path': str(self.root/'missing-model'),
                   'runtime': IMAGE, 'evaluator_python': self.ev['python']}
        source = self.root/'catalog-source.json'
        write(source, request)
        with patch.object(jobs, 'job', side_effect=AssertionError('image-only model')):
            with self.assertRaisesRegex(ValueError, '模型'):
                jobs.container_catalog(request, source, [self.data], self.attempt/'catalog.json')

    def test_gpu_replay_renderer_can_read_original_snapshot_and_model(self):
        from token_stage import frozen
        snapshot = self.root / 'samples.json'
        write(snapshot, [])
        evidence = {'groups': [{'snapshot': {'path': str(snapshot), 'sha256': sha256(snapshot)}}]}

        def run(argv, timeout, attempt, name):
            self.assertEqual(argv[0], 'mock-docker')
            write(argv[-1], {})
            return 0, ''

        with patch.object(frozen, 'job', self.job), patch.object(frozen, 'call', run), \
                patch.object(frozen, 'replay_inputs', return_value=evidence):
            frozen.render(self.attempt, {'quality_report': {'sha256': 'c' * 64}}, {'inputs': self.request},
                          None, [], {'root': str(self.model)}, {})
        _, reads, writes = self.calls[0]
        self.assertTrue({self.model, snapshot, self.attempt / 'render-gpu-inputs.json'} <= reads)
        self.assertEqual(writes, {self.attempt})

    def test_token_timeout_reaches_container_cleanup_before_per_case_diagnostic(self):
        from precision.token_run import measurement
        intercepted = []
        @contextmanager
        def command():
            try:
                yield ['mock-docker']
            except TimeoutError:
                intercepted.append('timeout')
                raise
        with patch.object(measurement, 'execute', side_effect=TimeoutError('deadline')):
            self.assertEqual(measurement.run_evaluator(command(), self.attempt, 5), 'deadline')
        self.assertEqual(intercepted, ['timeout'])

    def test_private_source_recheck_stays_in_image_and_is_archived(self):
        from precision.runtime.evalscope import jobs
        index = {'/opt/evalscope/lib/private.py': 'c' * 64}
        def launch(argv, folder, timeout):
            self.assertEqual(argv[0], 'mock-docker')
            self.assertEqual(argv[-2], 'verify-sources')
            self.assertEqual(load(argv[-1]), index)
            return {'returncode': 0}
        with patch.object(jobs, 'job', self.job), patch.object(jobs, 'execute', launch):
            proof = jobs.verify_sources(self.ev, index, self.attempt)
        self.assertTrue(proof)
        for path, digest in proof.items():
            self.assertEqual(sha256(path), digest)
        self.assertEqual(self.calls[0][2], set())

if __name__ == '__main__':
    unittest.main()
