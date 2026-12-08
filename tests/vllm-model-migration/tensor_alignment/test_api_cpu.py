"""L1 msProbe 原生真实输入、逐前向输出及部署映射的离线回归。"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
COMPARE = next((REPO / 'skills').rglob('vllm-precision-compare/scripts/compare.py'))
sys.path.insert(0, str(COMPARE.parent))
from comparison.npu_cpu.api import inputs, native_csv


def ref(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


class NativeAccuracy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.api = 'Torch.max.1.forward'
        self.x = {'type': 'torch.Tensor', 'datapath': 'x.pt', 'dtype': 'torch.float32', 'shape': [1]}
        self.dump = {'framework': 'pytorch', 'task': 'tensor', 'level': 'L1', 'dump_data_dir': 'dump_tensor_data',
                     'data': {self.api: {'input_args': [[self.x]], 'input_kwargs': {},
                                         'output': [dict(self.x), dict(self.x)]}}}
        path = self.root / 'dump_tensor_data' / 'x.pt'
        path.parent.mkdir()
        path.write_bytes(b'captured tensor')
        self.files = [ref(path)]

    def inputs(self):
        path = self.root / 'dump.json'
        path.write_text(json.dumps(self.dump))
        return inputs.load({'dump_json': ref(path), 'dump_files': self.files, 'api_names': [self.api]})

    def native(self, summary, outputs):
        def write(name, rows):
            path = self.root / name
            with path.open('w', newline='') as target:
                csv.writer(target).writerows(rows)
            return ref(path)
        base = self.api.removesuffix('.forward')
        result = write('result.csv', [['API name', 'Forward Test Success', 'Backward Test Success', 'Message'],
                                      [base, summary, 'SKIP', 'backward only']])
        details = write('details.csv', [['API Name', 'Status', 'Message', '最大绝对误差'],
                                        *[[self.api + '.output.' + str(i), status, message, measure]
                                          for i, status, message, measure in outputs],
                                        [base + '.backward.output.0', 'error', '', '8']])
        return native_csv.evaluate(result, details, {self.api: 2})[self.api]

    def test_only_real_inputs_are_accepted_and_hashes_rechecked(self):
        projection, files, gaps = self.inputs()
        self.assertEqual(list(projection['data']), [self.api])
        self.assertEqual(files, self.files)
        self.assertFalse(gaps)
        self.x.pop('datapath')
        _, _, gaps = self.inputs()
        self.assertIn(self.api, gaps)
        self.x['datapath'] = '../x.pt'
        self.assertIn(self.api, self.inputs()[2])
        self.x['datapath'] = 'x.pt'
        Path(self.files[0]['path']).write_bytes(b'later input')
        self.assertIn(self.api, self.inputs()[2])

    def test_native_summary_and_all_forward_outputs(self):
        for summary, statuses, expected in [
                ('pass', ['pass', 'pass'], 'pass'), ('FALSE', ['pass', 'warning'], 'warning'),
                ('warning', ['error', 'warning'], 'numeric_error'), ('error', ['pass', 'error'], 'numeric_error')]:
            with self.subTest(statuses=statuses):
                row = self.native(summary, [(i, status, '', '0.2') for i, status in enumerate(statuses)])
                self.assertEqual(row['status'], expected)
                self.assertEqual(len(row['outputs']), 2)

    def test_missing_duplicate_unknown_and_contradictory_evidence(self):
        for summary, outputs in [('pass', [(0, 'pass', '', '0')]),
                                 ('pass', [(0, 'pass', '', '0'), (0, 'pass', '', '0')]),
                                 ('pass', [(0, 'error', '', '1'), (1, 'pass', '', '0')]),
                                 ('false', [(0, 'different', '', ''), (1, 'pass', '', '0')])]:
            with self.subTest(outputs=outputs):
                self.assertNotIn(self.native(summary, outputs)['status'], ('pass', 'numeric_error', 'warning'))

    def test_skip_is_not_a_numeric_failure(self):
        for message, expected in [('not implemented for CPU', 'unsupported_cpu'),
                                  ('API Foo not support for acc_check. SKIP.', 'unsupported_api'),
                                  ('NPU out of memory', 'runtime_error')]:
            row = self.native('SKIP', [(0, 'SKIP', message, '')])
            self.assertEqual(row['status'], expected)

    def test_command_projects_to_recorded_mount_and_process_index(self):
        from comparison.npu_cpu.api import runtime
        mount = {'source': str(self.root), 'target': '/capture', 'read_only': False}
        declared = {'service': {'docker': {'mounts': [mount]}}}
        self.assertEqual(runtime.carrier_path(self.root / 'r1' / 'dump.json', 'docker', declared),
                         '/capture/r1/dump.json')
        with self.assertRaises(ValueError):
            runtime.carrier_path(self.root.parent / 'x.pt', 'docker', declared)
        mapping = {'devices': [{'physical_id': 7, 'logical_id': 4, 'visible_index': 0},
                               {'physical_id': 3, 'logical_id': 6, 'visible_index': 1}]}
        self.assertEqual(runtime.devices({'tp_size': 2, 'devices': ['7', '3']}, mapping), [0, 1])
        with self.assertRaises(ValueError):
            runtime.devices({'tp_size': 2, 'devices': ['3', '7']}, mapping)

    def test_worker_stages_the_checked_bytes(self):
        from comparison.npu_cpu.api import worker
        self.inputs()
        destination = self.root / 'staged'
        destination.mkdir()
        payload = {'dump': ref(self.root / 'dump.json'), 'files': self.files, 'apis': [self.api]}
        staged = worker.stage(payload, destination)
        self.assertEqual(list(json.loads(staged.read_text())['data']), [self.api])
        self.assertEqual((destination / 'dump_tensor_data/x.pt').read_bytes(), b'captured tensor')
        self.assertNotEqual((destination / 'dump_tensor_data/x.pt').stat().st_ino, Path(self.files[0]['path']).stat().st_ino)
        next_stage = self.root / 'second'
        next_stage.mkdir()
        Path(self.files[0]['path']).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            worker.stage(payload, next_stage)

    def captured(self, kind='synthetic'):
        def write(name, value):
            path = self.root / name
            path.write_text(json.dumps(value))
            return ref(path)
        from comparison.npu_cpu import api
        scope = {'case': {'subset': 'test', 'sample_id': '3'}, 'phase': 'decode', 'position': 2,
                 'prefix_token_ids': [1, 2], 'model_identity': 'a' * 64}
        topology = {'tp_size': 1, 'devices': ['1']}
        diag = write('diag.json', {**scope, 'format': 'npu-cpu-diagnostic-request-v1',
                     'npu_replay': {'topology': topology}, 'tensor_tolerances': {'floating_overrides': {}}})
        target = {'module_path': 'model.layer.0', 'occurrence': 1, 'rank': 0, 'input_sha256': '0' * 64}
        l0 = write('l0.json', {'format': 'npu-cpu-capture-v1', 'level': 'L0', 'evidence_kind': kind,
                               'diagnostic_request': diag, 'topology': topology, **scope})
        mod_req = {'capture': l0, 'diagnostic_request': diag}
        mod = write('module-report.json', {**scope, **mod_req, 'format': 'npu-cpu-module-report-v1',
                    'operation': 'module-cpu', 'task_id': 'vllm-precision-compare', 'status': 'completed',
                    'topology': topology, 'evidence_kind': kind, 'failed_modules': [target],
                    'evidence': {'request': write('module-input.json', mod_req)},
                    'modules': [{**target, 'result': 'fail'}]})
        self.inputs()
        row = {**target, 'forward_id': 'forward-2', 'ordinal': 4, 'module_type': 'torch.nn.Linear',
               'dump_json': ref(self.root / 'dump.json'), 'api_names': [self.api], 'dump_files': self.files}
        cap = {**scope, 'format': 'npu-cpu-capture-v1', 'diagnostic_request': diag, 'level': 'L1',
               'targets': [target], 'modules': [row], 'evidence_kind': kind, 'uncovered': [], 'topology': topology}
        req = {'diagnostic_request': diag, 'module_report': mod}
        def run():
            request = {**req, 'capture': write('capture.json', cap)}
            return api.run(request, write('compare-input.json', request), self.root)
        return cap, run

    def test_missing_deployment_reports_gap_without_launching_npu_tool(self):
        from unittest.mock import patch
        capture, run = self.captured()
        with patch('comparison.npu_cpu.api.runtime.launch', side_effect=AssertionError('device effect')):
            report = run()
        self.assertEqual(report['result'], 'insufficient_evidence')
        self.assertFalse(report['failed_apis'] or report['uncovered_apis'])
        self.assertEqual(report['uncovered'][0]['status'], 'missing_evidence')
        self.assertEqual(report['modules'][0]['apis'][0]['api'], self.api)

    def test_api_names_are_scoped_to_one_failed_module_occurrence(self):
        from unittest.mock import patch
        cap, run = self.captured()
        cap['modules'] *= 2
        with patch('comparison.npu_cpu.api.runtime.launch', side_effect=AssertionError('device effect')):
            self.assertTrue(run()['uncovered'])
        cap['targets'][0]['occurrence'] = 2
        with self.assertRaises(ValueError):
            run()

    def test_subprocess_uses_installed_cli_entry_and_materialized_input(self):
        from unittest.mock import patch
        from comparison.npu_cpu.api import worker
        import base64
        import os
        fake = self.root / 'fixture'
        (fake / 'msprobe').mkdir(parents=True)
        (fake / 'torch.py').write_text('class npu:\n is_available = staticmethod(lambda: True)\n device_count = staticmethod(lambda: 2)\n')
        (fake / 'torch_npu.py').write_text('')
        dist = fake / 'mindstudio_probe-0.0.dist-info'
        dist.mkdir()
        (dist / 'METADATA').write_text('Name: mindstudio-probe\nVersion: 0.0\n')
        (fake / 'msprobe/__init__.py').write_text('')
        (fake / 'msprobe/msprobe.py').write_text("""
import json
from pathlib import Path
import sys
def main():
    assert sys.argv[1] == 'acc_check' and sys.argv[-2:] == ['-d', '1']
    path = Path(sys.argv[sys.argv.index('-api_info') + 1])
    dump = json.loads(path.read_text())
    assert list(dump['data']) == ['Torch.max.1.forward']
    assert (Path(dump['dump_data_dir'])/'x.pt').read_bytes() == b'captured tensor'
    out = Path(sys.argv[sys.argv.index('-o') + 1])
    (out/'accuracy_checking_result_20261130.csv').write_text('summary')
    (out/'accuracy_checking_details_20261130.csv').write_text('details')
""")
        self.inputs()
        stage = self.root / 'worker'
        stage.mkdir()
        payload = {'dump': ref(self.root / 'dump.json'), 'files': self.files, 'apis': [self.api], 'visible_index': 1,
                   'executable_realpath': str(Path(sys.executable).resolve()), 'python': sys.executable, 'msprobe_version': '0.0'}
        with patch.dict(os.environ, {'PYTHONPATH': str(fake)}):
            outcome = worker.execute(payload, stage)
        self.assertEqual(outcome['returncode'], 0, outcome)
        self.assertEqual(base64.b64decode(outcome['csv']['details']['bytes']), b'details')

    def test_different_inputs_for_duplicate_occurrence_do_not_match(self):
        cap, run = self.captured()
        cap['modules'].append({**cap['modules'][0], 'input_sha256': 'f' * 64})
        result = run()
        self.assertFalse(result['modules'])
        self.assertIn('唯一', result['uncovered'][0]['reason'])

    def test_mixed_output_numeric_error_retains_warning_and_other_gaps(self):
        from comparison.npu_cpu import api
        cap, _ = self.captured()
        checked = {'api': self.api, 'kind': 'framework_api', **self.native(
            'warning', [(0, 'error', '', '2'), (1, 'warning', '', '0.2')])}
        gaps = []
        failed, _, warnings = api.summarize([{**cap['modules'][0], 'apis': [checked]}], gaps)
        self.assertEqual(len(failed), 1)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]['output_indices'], [1])

    def test_cpu_backend_message_does_not_match_cpu_in_list_of_other_backends(self):
        row = self.native('SKIP', [(0, 'SKIP', "Could not run aten::test with arguments from the 'NPU' backend. Available for CPU", '')])
        self.assertNotEqual(row['status'], 'unsupported_cpu')

    def test_native_receipt_and_worker_must_identify_same_forward(self):
        from comparison.npu_cpu.api import runtime
        def write(name, data):
            file = self.root / name
            file.write_text(json.dumps(data))
            return ref(file)
        cap, _ = self.captured(kind='runtime')
        cap.update(forward_id='f-1', trace_id='t-2', runtime_versions={'msprobe': '26'})
        worker = write('worker.json', {**cap, 'format': 'npu-cpu-worker-capture-v1'})
        source = {'path': str(self.root / 'deployment'), 'sha256': '1' * 64}
        handoff = {'worker_capture': {'receipt': {'path': str(self.root / 'prepare'), 'sha256': '2' * 64}}}
        plan = write('plan.json', {k: cap[k] for k in ('level', 'diagnostic_request', 'targets', 'case', 'position')})
        receipt = write('lease.json', {'tensor_bundle': worker, 'source': source, 'trace_id': cap['trace_id'],
                        'sample_key': cap['case']['sample_id'], 'plan': plan, 'preparation': handoff['worker_capture']['receipt']})
        cap.update(worker_capture=worker, source_receipt=receipt, reproduction={'status': 'reproduced', 'capture': worker})
        runtime.verified_worker(cap, source, handoff)
        cap['modules'][0]['rank'] = 1
        with self.assertRaisesRegex(ValueError, 'worker'):
            runtime.verified_worker(cap, source, handoff)

    def test_corrupt_native_output_file_limits_that_call_only(self):
        path = self.root / 'dump_tensor_data' / 'y.pt'
        path.write_bytes(b'original output')
        self.files.append(ref(path))
        self.dump['data'][self.api]['output'][0]['datapath'] = 'y.pt'
        _, actual_inputs, gaps = self.inputs()
        self.assertFalse(gaps)
        self.assertEqual(actual_inputs, self.files[:1])
        path.write_bytes(b'changed output')
        self.assertIn(self.api, self.inputs()[2])

    def test_report_binds_confirmed_failure_to_native_files_and_module(self):
        import base64
        from unittest.mock import patch
        cap, run = self.captured(kind='runtime')
        cap['evidence_kind'] = 'synthetic'
        context = {'visible': [0], 'physical': ['7'], 'msprobe_version': 'fixture',
                   'executable_realpath': '/usr/bin/python', 'python': '/usr/bin/python', 'runtime': {'kind': 'process'},
                   'inspection': {'path': '/fixture/inspection.json', 'sha256': 'f' * 64}, 'declared': {}}
        def native(kind, data):
            return {'name': f'accuracy_checking_{kind}_20261130000000.csv',
                    'bytes': base64.b64encode(data.encode()).decode()}
        csvs = {'summary': native('result', 'API name,Forward Test Success\nTorch.max.1,error\n'),
                'details': native('details', 'API Name,Status,Message,最大绝对误差\n'
                                  'Torch.max.1.forward.output.0,error,,7\nTorch.max.1.forward.output.1,pass,,0\n')}
        with patch('comparison.npu_cpu.api.runtime.prepare', return_value=context), \
                patch('comparison.npu_cpu.api.runtime.launch', return_value={'status': 'completed', 'csv': csvs}) as invoke:
            report = run()
        self.assertEqual(invoke.call_args.args[1]['files'], self.files)
        self.assertEqual(report['result'], 'mismatch')
        failure, = report['failed_apis']
        self.assertEqual({k: failure[k] for k in cap['targets'][0]}, cap['targets'][0])
        self.assertEqual((failure['api'], failure['status']), (self.api, 'numeric_error'))
        evidence = report['modules'][0]['native']
        for key in ('details', 'summary'):
            self.assertEqual(evidence[key], ref(Path(evidence[key]['path'])))
        self.assertEqual(evidence['comparison_basis'], 'same_inputs_npu_cpu_replay')

    def test_changed_interpreter_link_is_rejected_before_launching_worker(self):
        from unittest.mock import patch
        from comparison.npu_cpu.api import runtime
        marker = self.root / 'executed'
        replacement = self.root / 'changed'
        replacement.write_text('#!/bin/sh\ntouch ' + str(marker) + '\n')
        replacement.chmod(0o700)
        interpreter = self.root / 'python'
        interpreter.symlink_to(replacement)
        context = {'runtime': {'kind': 'process', 'env': {}}, 'python': str(interpreter),
                   'executable_realpath': str(Path(sys.executable).resolve())}
        with patch.object(runtime.subprocess, 'run', side_effect=AssertionError('unverified binary invoked')), \
                self.assertRaisesRegex(ValueError, '解释器'):
            runtime.launch(context, {})
        self.assertFalse(marker.exists())
