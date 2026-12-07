"""把同一份标准库启动程序交给服务 Python 或本机 GPU Python。"""
import base64
import io
import json
import os
from pathlib import Path
import zipfile

from ..evidence import safe_text, write_json
from ..runtime import command, execution

BOOT = """import base64, json, pathlib, runpy, sys, tempfile
payload = json.load(sys.stdin)
with tempfile.TemporaryDirectory(prefix='debug-tool-worker-') as directory:
    archive = pathlib.Path(directory) / 'worker.zip'
    archive.write_bytes(base64.b64decode(payload['archive']))
    sys.path.insert(0, str(archive))
    sys.argv = ['debug-tool-worker', json.dumps(payload['spec']), payload['name']]
    runpy.run_module('environment.worker', run_name='__main__')
"""


def bundle():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(__file__).with_name('environment').glob('*.py')):
            archive.write(path, 'environment/' + path.name)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def observed(raw):
    line, = [line for line in raw.splitlines() if line.startswith('DEBUG_TOOL_JSON=')]
    row = json.loads(line.removeprefix('DEBUG_TOOL_JSON='))
    if not isinstance(row, dict) or row.get('status') not in ('installed', 'reused', 'failed'):
        raise ValueError('无效的目标准备回执')
    if 'reason' in row:
        row['reason'] = safe_text(row['reason'])
    return row


def collect(spec, folder, identity, invoke):
    archive = bundle()
    result = {'schema_version': '1.0', 'environment': identity, 'request': spec, 'packages': {}}
    receipt = folder / 'debug-tool-preparation.json'
    for name in spec['packages']:
        payload = json.dumps({'spec': spec, 'name': name, 'archive': archive})
        try:
            row = observed(invoke(payload, folder / ('debug-tool-' + name)))
        except (OSError, ValueError, RuntimeError) as error:
            if isinstance(error.__cause__, KeyboardInterrupt):
                raise KeyboardInterrupt('调试包准备已取消') from error
            if error.__cause__ is not None and '清理未确认' in str(error):
                raise
            row = {'status': 'failed', 'reason': safe_text(error)}
        result['packages'][name] = row
        write_json(receipt, result)
    return result


def local_run(python, spec, folder):
    def invoke(payload, log):
        return command.run([python, '-B', '-c', BOOT], log, input_text=payload, timeout=900)
    return collect(spec, folder, {'kind': 'process', 'python': python}, invoke)


def service_run(request, resource, spec, folder):
    runtime = request['runtime']
    def invoke(payload, log):
        return execution.execute(execution.prefix(request, resource), ['-B', '-c', BOOT], log,
                                 input_text=payload, timeout=900, env={**os.environ, **runtime['env']},
                                 cwd=runtime.get('cwd') if resource['kind'] == 'process' else None)
    identity = {**resource, 'python': runtime['python']}
    return collect(spec, folder, identity, invoke)
