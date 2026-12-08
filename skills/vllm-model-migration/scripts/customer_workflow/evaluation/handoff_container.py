"""在冻结镜像内核验性能解释器及 CLI，并交付可直接消费的 argv。"""
import json
from pathlib import Path

from coordination.runtime import sources
from coordination.runtime.evidence import write
from install_evalscope import REQUIRED_PERF_OPTIONS
from . import handoff_probe
from .probe import Changed

INSPECT = """
import importlib.metadata, json, os, shutil, sys, sysconfig
from pathlib import Path
cli = shutil.which('evalscope')
print(json.dumps({'python': sys.executable, 'prefix': sys.prefix, 'scripts': sysconfig.get_path('scripts'),
                  'version': importlib.metadata.version('evalscope'), 'cli': cli,
                  'canonical_cli': bool(cli and Path(cli).resolve() == Path(cli) and os.access(cli, os.X_OK))}))
"""


def inputs(manifest):
    """从成功导出的客户交付物绑定性能计划和 tokenizer 的只读挂载。"""
    export = manifest.get('export_manifest')
    if not export:
        return []
    row = manifest['steps']['delivery']
    ref = row['receipt']
    if row['status'] != 'completed' or ref['path'] != export:
        raise ValueError('性能输入未绑定本次交付回执')
    receipt = sources.bound(ref)
    delivered = manifest['deliverables']
    if (receipt.get('status') != 'ready' or receipt.get('run_id') != manifest['run_id']
            or receipt.get('deliverables') != delivered):
        raise ValueError('性能输入未绑定本次成功导出')
    published = {key: sources.bound(ref) for key, ref in delivered.items()}
    plan = published['benchmark_plan']
    tokenizer = Path(plan['tokenizer_path'])
    paths = [str(tokenizer), *(ref['path'] for ref in delivered.values())]
    return sorted(set(paths))


def check(expected, folder):
    from evalscope_container import job, launch_args
    runtime = expected['runtime']
    env = {**expected['env'], 'PYTHONDONTWRITEBYTECODE': '1'}
    read = expected.get('read_mounts', [])
    python = expected['benchmark_python']
    cli = expected['evalscope_executable']
    work = folder / 'work'
    outputs = folder / 'outputs'
    work.mkdir()
    outputs.mkdir()
    options = dict(read=read, write=[work, outputs], cwd=work, env=env)
    with job(runtime, [python, '-I', '-B', '-c', INSPECT], **options) as cmd:
        observed = json.loads(handoff_probe.call(folder, 'python', cmd, None))
    resolved = observed.pop('cli')
    if not observed.pop('canonical_cli') or cli != resolved:
        raise Changed('容器内 EvalScope CLI 的路径或身份变化')
    handoff_probe.python_identity(json.dumps(observed), expected)
    with job(runtime, [cli, 'perf', '--help'], **options) as cmd:
        help_text = handoff_probe.call(folder, 'perf-help', cmd, None)
    if any(option not in help_text for option in REQUIRED_PERF_OPTIONS):
        raise ValueError('容器内 perf --help 缺少约定的 CLI 参数')
    launch = {'read_mounts': read, 'work_dir': str(work), 'output_dir': str(outputs),
              'python_argv': launch_args(runtime, [python], **options),
              'evalscope_argv': launch_args(runtime, [cli], **options)}
    write(folder / 'container-launch.json', launch)
    return {**expected, 'env': env, 'launch': launch}
