"""替代 Docker CLI 与 NPU 采集进程，实际运行独立的 PyTorch CPU 子进程。"""
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from build_tensor_stage_fixture import get, put
import test_customer_verdicts as customer

FIXTURE = Path(__file__).resolve().parent
IDENTITY = {'container_id': 'a'*64, 'image_id': 'sha256:' + 'b'*64, 'started_at': 'test-start'}


def flow(test, quantization=None, *, graph_mode=None):
    value = customer.CustomerVerdicts()
    original = value.fixture_model

    def model():
        protocol, source = original()
        root = value.root
        for name in ('host','target','bin'):
            (root/name).mkdir()
        report = get(source)
        if quantization:
            report['inputs']['model']['quantization'] = quantization
        if graph_mode:
            report['inputs']['service'] = {'command':['--dtype','bfloat16','--compilation-config',
                                                      json.dumps({'cudagraph_mode':graph_mode})]}
        prep = put(root/'prep.json', {'probe': {'executable': sys.executable,
                   'executable_realpath': str(Path(sys.executable).resolve())}, 'config': {
                   'path': str(root/'host/config.json'), 'runtime_path': str(root/'target/config.json')}})
        runtime = put(root/'runtime.json', {'runtime': {'env': {}}})
        handoff = put(root/'handoff.json', {'model': report['inputs']['model'], 'worker_capture': {'receipt': prep},
                      'resource': {'kind': 'docker', 'identity': IDENTITY}, 'final_service': {'state': 'retained'},
                      'effective_runtime': runtime})
        report['detailed_report']['handoff_sha256'] = handoff['sha256']
        return protocol, put(Path(source['path']), report)
    value.fixture_model = model
    value.setUp()
    test.addCleanup(value.doCleanups)
    return value


@contextmanager
def enabled(flow, capture):
    root = flow.root
    put(root/'template.json', get(capture))
    put(root/'inspect.json', [{'Id': IDENTITY['container_id'], 'Image': IDENTITY['image_id'],
        'State': {'StartedAt': IDENTITY['started_at'], 'Running': True}, 'Mounts': [
            {'Type': 'bind', 'Source': str(root/'host'), 'Destination': str(root/'target')}]}])
    docker = root/'bin/docker'
    docker.write_text('#!' + sys.executable + '\n' + (FIXTURE/'docker.py').read_text())
    docker.chmod(0o755)
    # Only the hardware child is replaced. The production stage, compare CLI and bootstrap execute normally.
    (root/'bin/sitecustomize.py').write_text((FIXTURE/'host_site.py').read_text())
    with patch.dict(os.environ, {'L0_FIXTURE': str(root), 'FIXTURE_TORCH': version('torch'),
                    'FIXTURE_COLLECTOR': str(FIXTURE), 'PATH': str(root/'bin') + os.pathsep + os.environ['PATH'],
                    'PYTHONPATH': str(root/'bin')}):
        yield
    if (root/'torch-on-host').exists():
        raise AssertionError('宿主进程尝试导入 PyTorch')
