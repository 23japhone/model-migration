"""同一任务只重读变化的资产，记录实际参与摘要的字节。"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_customer_contract import SCRIPTS


class AssetCacheTests(unittest.TestCase):
    def test_changed_shard_with_restored_mtime_and_run_isolation(self):
        import task_assets
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            a, b = root / 'a', root / 'b'
            a.write_bytes(b'first')
            b.write_bytes(b'second')
            reads = []
            original = task_assets.read_digest
            def measured(path, *args):
                reads.append(path.stat().st_size)
                return original(path, *args)
            with patch.object(task_assets, 'read_digest', measured):
                with task_assets.scope(root / 'run1', 'task-id'):
                    for path in (a, b, b, a):
                        task_assets.record(path)
                    self.assertEqual(reads, [5, 6])
                    before = b.stat()
                    b.write_bytes(b'NEW123')
                    os.utime(b, ns=(before.st_atime_ns, before.st_mtime_ns))
                    self.assertNotEqual(task_assets.record(b)['sha256'], task_assets.record(a)['sha256'])
                    self.assertEqual(reads, [5, 6, 6])
                with task_assets.scope(root / 'run2', 'task-id'):
                    task_assets.record(a)
                    self.assertEqual(reads, [5, 6, 6, 5])
