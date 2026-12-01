"""核对缓存注册与交接的现场边界。"""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_customer_contract import SCRIPTS
SCRIPTS_VERIFY = SCRIPTS.parent / 'skills/vllm-migration-execute/skills/verify-agent/scripts'
sys.path.insert(0, str(SCRIPTS_VERIFY))


class CarrierReuseTests(unittest.TestCase):
    def test_registration_skips_second_probe_and_rechecks_changed_input(self):
        from coordination.runtime.sources import ref
        from task_assets import scope
        from verification.runtime import registration as reg, registration_cache as cache
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            prepared = root / 'prepare.json'
            image = 'sha256:' + 'a' * 64
            prepared.write_text(json.dumps({'tasks': {'image': {'asset': {'image_id': image}}}}))
            request = {'handoffs': {'prepare': ref(prepared)}, 'model': {'root': '/weights', 'runtime_root': '/model'},
                       'runtime': {'kind': 'docker', 'env': {}}, '_architectures': ['A'], 'npu': {'devices': [0]}}
            receipt = {'schema_version': '1.0', 'task_id': 'vllm-model-register', 'status': 'completed',
                       'conclusions': {'registration': 'pass'}, 'details': {'action': 'checked'}}
            checked = {'mode': 'source', 'runtime': {'plugins': [], 'import_roots': ['/opt/vllm']}}
            resource = {'identity': {'image_id': image, 'container_id': 'cid'}, 'kind': 'docker', 'ownership': 'owned'}
            current = {'container_id': 'cid', 'raw': {'Config': {'Env': []}, 'Mounts': [
                {'Destination': '/model', 'Source': '/weights', 'RW': False, 'Type': 'bind'}]}}
            def respond(prefix, argv, *args, **kwargs):
                return json.dumps({'manifest': '/run/result'} if '--request' in argv else receipt)
            with scope(root, 'task'), patch.object(reg, 'material', return_value=(root, 'check.py', {}, checked)), \
                    patch.object(reg, 'stage', return_value=('check.py', '/check', '/run')) as stage, \
                    patch.object(reg, 'execute', side_effect=respond), patch.object(cache.docker, 'inspect', return_value=current), \
                    patch.object(cache.docker, 'assert_identity'), patch.object(cache, 'run', return_value=''):
                for attempt in ['first', 'retry', 'plugin']:
                    directory = root / attempt
                    directory.mkdir()
                    if attempt == 'plugin':
                        checked['runtime']['plugins'] = ['custom']
                    self.assertEqual(reg.check(request, resource, [], directory), receipt)
                    self.assertEqual((directory / 'registration-reuse.json').exists(), attempt == 'retry')
                self.assertEqual(stage.call_count, 2)

    def test_changed_worker_start_time_blocks_handoff(self):
        from verification.runtime import carrier
        workers = {'listener_identities': [], 'npu_processes': [{'device': 0, 'pid': 42, 'identity': {'start_ticks': 1}}]}
        current = {**workers, 'npu_processes': [{'device': 0, 'pid': 42, 'identity': {'start_ticks': 2}}]}
        with patch.object(carrier, 'validate'), patch.object(carrier, 'running_evidence', return_value=current):
            with self.assertRaisesRegex(ValueError, '启动身份'):
                carrier.final_handoff({}, {}, Path('/unused'), {'workers': workers})
