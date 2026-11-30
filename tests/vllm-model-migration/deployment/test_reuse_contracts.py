"""跨阶段的复用边界与旧证据回退。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'skills/vllm-migration-execute/scripts'),
               str(ROOT / 'skills/vllm-migration-execute/skills/verify-agent/scripts'),
               str(ROOT / 'skills/vllm-migration-execute/skills/vllm-model-precheck/scripts'),
               str(ROOT / 'skills/vllm-migration-prepare/skills/vllm-dataset-prepare/scripts')]


class ReuseContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_subjects_share_one_copy_but_keep_selection_and_limits(self):
        from dataset_prepare import native_layout
        from dataset_prepare.request import normalize_request
        from evaluation.test_dataset_layout import ceval
        from task_assets import scope
        raw = self.root / 'ceval'
        ceval(raw)
        assets = []
        with scope(self.root / 'run', 'task'), patch.object(native_layout, 'copy_verified', wraps=native_layout.copy_verified) as copy:
            for subject, limit in [('accountant', 2), ('advanced_mathematics', 5)]:
                request = normalize_request({'source': 'local', 'path': str(raw), 'recipe': 'ceval', 'layout': 'evalscope',
                                             'split': 'val', 'subjects': [subject], 'selection': {'limit': limit}})
                asset = native_layout.prepare_asset(request, raw, self.root)
                assets.append(asset)
                self.assertEqual(asset['selection']['subjects'], [subject])
                self.assertEqual(asset['selection']['count'], limit)
                self.assertEqual(copy.call_count, 6)
        self.assertEqual(assets[0]['path'], assets[1]['path'])

    def test_digest_publication_racing_readers_and_symlink_redirect(self):
        import task_assets
        a, b, link = [self.root / name for name in ('a', 'b', 'link')]
        a.write_bytes(b'one')
        b.write_bytes(b'two')
        link.symlink_to(a)
        with task_assets.scope(self.root / 'run', 'task'), patch.object(task_assets, 'read_digest', wraps=task_assets.read_digest) as read:
            with ThreadPoolExecutor(max_workers=4) as pool:
                hashes = list(pool.map(task_assets.sha256, [link] * 4))
            self.assertEqual(len(set(hashes)), 1)
            self.assertEqual(read.call_count, 1)
            link.unlink()
            link.symlink_to(b)
            self.assertNotEqual(task_assets.sha256(link), hashes[0])
            self.assertEqual(read.call_count, 2)

    def test_changed_mount_or_missing_evidence_reads_container(self):
        import task_assets
        from verification.runtime import model_mount, probe
        path = self.root / 'shard'
        path.write_bytes(b'weights')
        with task_assets.scope(self.root / 'run', 'task'):
            digest = task_assets.sha256(path)
            model = {'root': str(self.root), 'runtime_root': str(self.root), 'files': {'shard': digest}}
            mount = {'Type': 'bind', 'RW': False, 'Source': str(self.root), 'Destination': str(self.root)}
            resource = {'kind': 'docker', 'identity': {'container_id': 'cid'}}
            current = {'container_id': 'cid', 'raw': {'Mounts': [mount]}}
            with patch.object(model_mount.docker, 'inspect', return_value=current), patch.object(model_mount.docker, 'assert_identity'):
                states = model_mount.tickets(model, resource, self.root)
                with patch.object(Path, 'open', side_effect=AssertionError('重复读取权重')):
                    self.assertTrue(probe.inspect_files({str(path): digest}, states)[str(path)]['match'])
                mount['Source'] = str(self.root.parent)
                self.assertEqual(model_mount.tickets(model, resource, self.root), {})
                path.write_bytes(b'changed')
                self.assertFalse(probe.inspect_files({str(path): digest}, states)[str(path)]['match'])

    def test_unverified_local_image_never_promotes_official_support(self):
        from model_precheck.routing import choose_route
        from migration_contracts.local_image import matches
        image = 'sha256:' + '1' * 64
        sources = {key: {'kind': 'installed_package', 'distribution': key, 'image_id': image} for key in ('vllm', 'vllm_ascend')}
        request = {'sources': sources, 'local_trial_image_id': image}
        facts = {'errors': [], 'model': {'architectures': ['A']}, 'optional': {'implementation': None, 'adaptation': None},
                 'registry': {'complete': True, 'entries': [{'architecture': 'A', 'registered': True, 'implementation': {'class_name': 'A'}}]},
                 'reviews': []}
        result = choose_route(request, facts)
        self.assertEqual((result['route'], result['version_materials']), ('runtime_trial', 'not_evaluated'))
        verify = {'service': {'docker': {'image_id': image}}}
        self.assertTrue(matches({'inputs': request}, verify))
        verify['build'] = {}
        self.assertFalse(matches({'inputs': request}, verify))
        facts['reviews'] = [{'validated': True, 'topic': 'version_pair', 'conclusion': 'fail'}]
        self.assertEqual(choose_route(request, facts)['route'], 'blocked')

    def test_finalize_checks_current_raw_bytes_without_second_review(self):
        from execution.runner import confirm_review
        from migration_contracts.review import snapshot
        from task_assets import sha256
        paths = {name: self.root / name for name in ('raw', 'body', 'cases', 'inputs', 'handoff')}
        for path in paths.values():
            path.write_text('{}')
        response = {'path': str(paths['body']), 'sha256': sha256(paths['body']), 'raw_path': str(paths['raw']),
                    'raw_sha256': sha256(paths['raw'])}
        case = {'id': 'chat', 'kind': 'chat', 'required': True, 'semantic': 'review_required', 'protocol': 'pass',
                'response': response}
        paths['cases'].write_text(json.dumps([case]))
        raw = {'inputs': {'cases': [case]}, 'evidence': {key: str(value) for key, value in paths.items()},
               'detailed_report': {'cases': [case], 'handoff_sha256': sha256(paths['handoff'])}}
        judgments = {'chat': {'reason': '正确', 'verdict': 'pass', 'response_sha256': response['sha256']}}
        review = {'inputs': {'cases': judgments}, 'detailed_report': {'evidence_binding': snapshot(raw, judgments)}}
        ref = {'path': '/review.json', 'sha256': 'a' * 64}
        with patch('execution.runner.delegate', side_effect=AssertionError('重复委托')):
            self.assertEqual(confirm_review(ref, review, raw, self.root, 'r'), {'review_bound': ref})
            paths['raw'].write_text('changed')
            with self.assertRaises(ValueError):
                confirm_review(ref, review, raw, self.root, 'r')

    def test_public_image_plan_accepts_pinned_reuse_and_rejects_known_conflict(self):
        import subprocess
        entry = ROOT / 'skills/vllm-migration-prepare/skills/vllm-image-prepare/scripts/prepare.py'
        image = 'sha256:' + 'b' * 64
        request = {'source': 'reuse', 'reference': 'private:test', 'expected_image_id': image,
                   'platform': 'linux/arm64', 'hardware': {'name': '910B', 'family': 'Atlas'},
                   'recipe': {'vllm': '1.0', 'vllm_ascend': '1.0'}}
        path = self.root / 'image.json'
        argv = [sys.executable, '-B', str(entry), '--request', str(path), '--plan',
                '--work-root', str(self.root / 'runs'), '--run-id', 'test']
        path.write_text(json.dumps(request))
        valid = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        request['recipe']['hardware_families'] = ['other-hardware']
        path.write_text(json.dumps(request))
        invalid = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertFalse((self.root / 'runs').exists())

    def test_package_code_change_invalidates_native_measurements(self):
        from task_assets.environment import package_state
        from types import SimpleNamespace
        source = self.root / 'adapter.py'
        source.write_text('version = 1')
        package = SimpleNamespace(files=[Path('adapter.py')], locate_file=lambda name: self.root / name,
                                  read_text=lambda name: None)
        first = package_state(package)
        source.write_text('version = 2')
        self.assertNotEqual(first, package_state(package))
