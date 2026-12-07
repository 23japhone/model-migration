"""在临时服务 Python 中用真实 pip 验证安装、复用和失败隔离。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

VERIFY = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent'
sys.path[:0] = [str(VERIFY / 'scripts'), str(VERIFY.parents[3] / 'scripts')]
from verification.debug_tools.transport import local_run


def wheel(folder, name, version, files, requires=()):
    stem = name.replace('-', '_') + '-' + version
    meta = stem + '.dist-info/'
    contents = dict(files)
    contents[meta + 'WHEEL'] = 'Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    contents[meta + 'METADATA'] = f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n'
    contents[meta + 'METADATA'] += ''.join(f'Requires-Dist: {req}\n' for req in requires)
    contents[meta + 'RECORD'] = ''.join(f'{item},,\n' for item in [*contents, meta + 'RECORD'])
    path = folder / (stem + '-py3-none-any.whl')
    with zipfile.ZipFile(path, 'w') as output:
        for entry, data in contents.items():
            output.writestr(entry, data)
    with (folder / 'SHA256SUMS').open('a') as sums:
        sums.write(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.name + '\n')
    return path


def fixture(folder):
    wheel(folder, 'fixture-helper', '1', {'fixture_helper.py':'ready=True'})
    probe = wheel(folder, 'mindstudio-probe', '26.0.0', {
        'msprobe/__init__.py':'', 'msprobe/pytorch/__init__.py':
        'import fixture_helper\nclass PrecisionDebugger: pass\n'}, ['fixture-helper==1'])
    mindie = wheel(folder, 'mindie-debugger', '0.1.4', {
        'mindie_debugger/__init__.py':'','mindie_debugger/precision.py':
        'class MemoryWatchpoint:\n    watch = check = lambda self: None\n'})
    return probe, mindie


class OfflineInstall(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.wheels = self.root / 'wheels'
        self.wheels.mkdir()
        self.probe, self.mindie = fixture(self.wheels)
        subprocess.run([sys.executable, '-m', 'venv', str(self.root/'env')], check=True)
        self.python = str(self.root/'env/bin/python')
        self.spec = {'packages': {'mindstudio-probe': None, 'mindie-debugger': None},
                     'wheelhouse': str(self.wheels), 'native': False}

    def prepare(self):
        return local_run(self.python, self.spec, self.root)['packages']

    def test_install_both_and_reuse_without_sources(self):
        rows = self.prepare()
        self.assertEqual([r['status'] for r in rows.values()], ['installed','installed'], rows)
        self.wheels.rename(self.root/'gone')
        self.assertEqual([r['status'] for r in self.prepare().values()], ['reused','reused'])

    def test_bad_probe_does_not_block_mindie(self):
        self.probe.write_bytes(b'bad checksum')
        rows = self.prepare()
        self.assertEqual(rows['mindstudio-probe']['status'], 'failed', rows)
        self.assertIn('SHA256', rows['mindstudio-probe']['reason'])
        self.assertEqual(rows['mindie-debugger']['status'], 'installed')

    def test_read_only_and_version_conflict_preserve_environment(self):
        self.spec['read_only'] = True
        self.assertTrue(all(row['after'] is None for row in self.prepare().values()))
        self.spec.pop('read_only')
        self.prepare()
        self.spec['packages']['mindstudio-probe'] = '99'
        row = self.prepare()['mindstudio-probe']
        self.assertEqual((row['status'], row['before'], row['after']), ('failed','26.0.0','26.0.0'))
        self.assertIn('版本不匹配', row['reason'])

    def test_resolver_refuses_to_replace_an_existing_dependency(self):
        old = wheel(self.wheels, 'fixture-helper', '0', {'fixture_helper.py':'ready=False'})
        subprocess.run([self.python,'-m','pip','install','--no-index',str(old)], check=True, capture_output=True)
        row = self.prepare()['mindstudio-probe']
        self.assertEqual(row['status'], 'failed')
        self.assertIn('替换已有依赖 fixture-helper', row['reason'])
        self.assertIsNone(row['after'])

    def test_missing_native_extension_does_not_install_basic_wheel(self):
        self.spec['native'] = True
        rows = self.prepare()
        self.assertEqual(rows['mindstudio-probe']['status'], 'failed')
        self.assertIsNone(rows['mindstudio-probe']['after'])
        self.assertIn('aclgraph_dump_ext', rows['mindstudio-probe']['reason'])
        self.assertEqual(rows['mindie-debugger']['status'], 'installed')

    def test_concurrent_preparations_recheck_under_lock(self):
        self.spec['packages'] = {'mindstudio-probe': None}
        attempts = [self.root / name for name in ('one','two')]
        for path in attempts:
            path.mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda path: local_run(self.python, self.spec, path), attempts))
        statuses = [r['packages']['mindstudio-probe']['status'] for r in results]
        self.assertCountEqual(statuses, ['installed', 'reused'])

    def test_only_missing_package_is_installed(self):
        for preinstalled, missing in [(self.mindie,'mindstudio-probe'), (self.probe,'mindie-debugger')]:
            with self.subTest(missing=missing):
                subprocess.run([self.python,'-m','pip','install','--no-index','--find-links',str(self.wheels),
                                str(preinstalled)], check=True, capture_output=True)
                rows = self.prepare()
                self.assertEqual(rows[missing]['status'],'installed', rows)
                self.assertEqual({r['status'] for r in rows.values()},{'installed','reused'})
                subprocess.run([self.python,'-m','pip','uninstall','-y','mindstudio-probe','mindie-debugger'],
                               check=True, capture_output=True)
