import os
from pathlib import Path
import sys


class BlockTorch:
    def find_spec(self, name, path, target=None):
        if name == 'torch':
            Path(os.environ['L0_FIXTURE'], 'torch-on-host').touch()
            raise ImportError('no host PyTorch')


sys.meta_path.insert(0, BlockTorch())
if Path(sys.argv[0]).name == 'precision.py':
    sys.path.insert(0, str(Path(sys.argv[0]).parent))
    from tensor_stage.npu_cpu import capture
    capture.release_skill = lambda name: Path(os.environ['FIXTURE_COLLECTOR'])
