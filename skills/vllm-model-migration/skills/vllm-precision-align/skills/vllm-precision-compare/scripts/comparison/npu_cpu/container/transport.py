"""用固定容器身份运行一次独立的可取消作业，通过标准输入传送代码和小型元数据。"""
import base64
import io
import json
from pathlib import Path
import re
import signal
import subprocess
import uuid
from zipfile import ZipFile, ZIP_DEFLATED

from migration_contracts import target_job
from ...evidence import bound, json_text


def inspect(identity):
    cid = identity['container_id']
    if not re.fullmatch('[0-9a-f]{64}', cid):
        raise ValueError('L0 需要完整 Docker 容器 ID')
    try:
        run = subprocess.run(['docker', 'inspect', '--type', 'container', cid], capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('检查原采集容器超时：' + cid) from exc
    if run.returncode:
        raise ValueError('无法检查原采集容器：' + cid)
    entry, = json.loads(run.stdout)
    if (entry['Id'], entry['Image'], entry['State']['StartedAt'], entry['State']['Running']) != (
            cid, identity['image_id'], identity['started_at'], True):
        raise ValueError('采集容器已停止或启动身份变化：' + cid)
    return entry['Mounts']


def mapped(path, mounts):
    matches = [m for m in mounts if m['Type'] == 'bind' and path.is_relative_to(m['Source'])]
    if len(matches) != 1:
        raise ValueError('张量或配置缺少唯一 bind mount：' + str(path))
    selected, = matches
    target = Path(selected['Destination']) / path.relative_to(selected['Source'])
    if any(m is not selected and target.is_relative_to(m['Destination'])
           and Path(m['Destination']).is_relative_to(selected['Destination']) for m in mounts):
        raise ValueError('张量或配置在容器内被其他挂载遮挡：' + str(target))
    return str(target)


def code_archive():
    scripts = Path(__file__).resolve().parents[3]
    files = sorted((scripts / 'comparison').rglob('*.py'))
    files.append(scripts.parent / 'assets/tensor-tolerances.json')
    output = io.BytesIO()
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(scripts.parent))
    return base64.b64encode(output.getvalue()).decode('ascii')


def interrupted(signum, frame):
    raise KeyboardInterrupt('容器 L0 作业被取消')


def compute(identity, handoff, payload, folder):
    runtime = bound(handoff['effective_runtime']).value['runtime']
    prefix = ['docker', 'exec', '-i']
    if runtime.get('cwd'):
        prefix.extend(('--workdir', runtime['cwd']))
    for key, value in runtime['env'].items():
        prefix.extend(('--env', key + '=' + value))
    prefix.extend([identity['container_id'], payload['python'], '-I', '-B', '-c', Path(target_job.__file__).read_text()])
    job = uuid.uuid4().hex
    boot = Path(__file__).with_name('bootstrap.py').read_text()
    command = [*prefix, 'module-cpu', job, payload['python'], '-B', '-c', boot]
    data = json_text({**payload, 'archive': code_archive()})
    original = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = subprocess.run(command, input=data, text=True, capture_output=True, timeout=13900)
    except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
        try:
            subprocess.run([*prefix, 'cancel', job], stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as cleanup:
            raise ValueError('L0 作业取消未确认，容器 ID ' + identity['container_id'] + ' 作业 ' + job) from cleanup
        if isinstance(exc, subprocess.TimeoutExpired):
            raise ValueError('容器内 CPU 复算超时，已请求取消作业 ' + job) from exc
        raise
    finally:
        signal.signal(signal.SIGTERM, original)
    (folder / 'l0-container.stderr.log').write_text(result.stderr, encoding='utf-8')
    if result.returncode:
        lines = [s for s in result.stderr.splitlines() if s and not s.startswith('VLLM_VERIFY_JOB=')]
        raise ValueError('容器 L0 复算失败：' + (lines[-1][:450] if lines else str(result.returncode)))
    frames = [line.removeprefix('VLLM_L0_RESULT=') for line in result.stdout.splitlines()
              if line.startswith('VLLM_L0_RESULT=')]
    if len(frames) != 1:
        raise ValueError('容器 CPU 作业未返回唯一的数值报告')
    return json.loads(frames[0])
