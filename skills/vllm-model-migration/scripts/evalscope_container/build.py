"""只用发布资源与本次安装参数生成 Docker 构建上下文，按实际镜像 ID 读取结果。"""
import json
from pathlib import Path
import re
import shutil

from evalscope_installation import DEFAULT_IMAGE, validate_container
from skill_paths import plugin_root
from .run import job, validate

INSPECT_FIELDS = '{"Id":{{json .Id}},"Os":{{json .Os}},"Architecture":{{json .Architecture}}}'
RECEIPT = """
import json
from pathlib import Path
print(json.dumps({'installer_stdout': Path('/opt/evalscope-build/install.log').read_text(),
                  'image_path': Path('/opt/evalscope-build/image-path').read_text()}))
"""


def build(container, options, attempt, command):
    base = validate_container(container).get('image', DEFAULT_IMAGE)
    context = attempt / 'evalscope-build'
    context.mkdir()
    skill = plugin_root()
    shutil.copyfile(skill / 'assets/evalscope.Dockerfile.template', context / 'Dockerfile')
    shutil.copyfile(skill / 'scripts/install_evalscope.py', context / 'install_evalscope.py')
    shutil.copyfile(Path(__file__).with_name('image_setup.py'), context / 'image_setup.py')
    (context / 'options.json').write_text(json.dumps(options, ensure_ascii=False, sort_keys=True))
    iidfile = attempt / 'evalscope-image.id'
    # 每次显式升级都让安装器重新执行，其余构建复用 Docker 的内容缓存。
    flags = ['--no-cache'] if options.get('upgrade') else []
    command(['docker', 'build', *flags, '--build-arg', 'BASE_IMAGE=' + base,
             '--iidfile', str(iidfile), str(context)], attempt, 'evalscope-build')
    iid = iidfile.read_text().strip()
    # 在进一步将其作为命令参数前先校验来自构建器的 ID。
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', iid):
        raise ValueError('Docker 构建没有返回完整镜像 ID')
    inspect = ['docker', 'image', 'inspect', '--format', INSPECT_FIELDS, iid]
    row = json.loads(command(inspect, attempt, 'evalscope-image', 30))
    if not isinstance(row, dict) or row.get('Id') != iid:
        raise ValueError('Docker 构建的镜像与实际 inspect 身份不一致')
    runtime = validate({'kind': 'docker', 'image_id': iid, 'platform': row['Os'] + '/' + row['Architecture']})
    with job(runtime, ['python3', '-I', '-c', RECEIPT]) as argv:
        observation = json.loads(command(argv, attempt, 'evalscope-install', 60))
    return runtime, observation
