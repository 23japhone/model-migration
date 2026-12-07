"""选择并校验离线 wheel、上游发布物或固定源码的原生扩展构建。"""
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import quote
from urllib.request import urlopen
import zipfile


PROBE = 'mindstudio-probe'
MINDIE = 'mindie-debugger'
PROBE_VERSION = '26.0.0'
MINDIE_VERSION = '0.1.4'
GIT_SOURCE = 'https://github.com/Ascend/msprobe.git'
REVISION = '7ae8857f16ced36aca1a7138de21c09a4c6e9925'
MINDIE_FILE = 'mindie_debugger-0.1.4-py3-none-any.whl'
MINDIE_URL = 'https://github.com/mindie-agent/debugger/releases/download/v0.1.4/' + MINDIE_FILE
MINDIE_SHA = 'ef67bbf56a58d9e6f2b23d4ef7edb5f42a048dbfc8dec7c06481851798ed1974'


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def checked_copy(stream, target, expected):
    with target.open('xb') as output:
        shutil.copyfileobj(stream, output)
    if digest(target) != expected:
        target.unlink()
        raise ValueError('SHA256 不匹配：' + target.name)
    return target


def fetch(url, folder, name, expected):
    if not url.startswith('https://') or Path(name).name != name or not name.endswith('.whl'):
        raise ValueError('发布物 URL 或文件名无效')
    with urlopen(url, timeout=60) as response:
        return checked_copy(response, folder / name, expected)


def compatible(names, package, version):
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
    from pip._vendor.packaging.version import Version
    priority = {tag: i for i, tag in enumerate(sys_tags())}
    matches = []
    for name in names:
        try:
            dist, ver, _, tags = parse_wheel_filename(name)
        except InvalidWheelFilename:
            continue
        ranks = [priority[t] for t in tags if t in priority]
        if ranks and dist == canonicalize_name(package) and ver == Version(version):
            matches.append((min(ranks), name))
    if not matches:
        raise ValueError(f'缺少匹配当前 Python 和平台的 {package}=={version} wheel')
    return min(matches)[1]


def no_url_requirements(path):
    from pip._vendor.packaging.requirements import Requirement
    with zipfile.ZipFile(path) as archive:
        metadata, = [n for n in archive.namelist() if n.endswith('.dist-info/METADATA') and n.count('/') == 1]
        requirements = BytesParser().parsebytes(archive.read(metadata)).get_all('Requires-Dist', [])
    if any(Requirement(req).url for req in requirements):
        raise ValueError('离线 wheel 含直接 URL 依赖：' + path.name)


def offline(folder, private, package, version):
    sums = {}
    for line in (folder / 'SHA256SUMS').read_text().splitlines():
        match = re.fullmatch(r'([a-fA-F0-9]{64}) [ *]([^/\\\s]+\.whl)', line)
        if match:
            checksum, name = match.groups()
            if name in sums:
                raise ValueError('SHA256SUMS 重复文件名：' + name)
            sums[name] = checksum.lower()
    name = compatible(sums, package, version)
    # pip 只可发现已复制、逐字节校验且声明本地可解析依赖的 wheel。
    for filename, expected in sums.items():
        source = folder / filename
        target = private / filename
        try:
            if source.is_symlink() or not source.is_file():
                raise ValueError('离线 wheel 缺失或为链接：' + filename)
            with source.open('rb') as stream:
                checked_copy(stream, target, expected)
            no_url_requirements(target)
        except (OSError, ValueError, zipfile.BadZipFile):
            target.unlink(missing_ok=True)
            if filename == name:
                raise
    return private / name, 'wheelhouse'


def native_wheel(folder, version):
    if version != PROBE_VERSION:
        raise ValueError('固定 ACLGraph 源码版本不匹配，请提供对应版本的离线扩展 wheel')
    tree = folder / 'source'
    subprocess.run(['git', 'init', '-q', str(tree)], check=True)
    subprocess.run(['git', '-C', str(tree), 'fetch', '--depth=1', GIT_SOURCE, REVISION], check=True)
    subprocess.run(['git', '-C', str(tree), 'checkout', '-q', '--detach', REVISION], check=True)
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'],
               UV_PYTHON=sys.executable, UV_PYTHON_DOWNLOADS='never')
    subprocess.run([sys.executable, 'build.py', '-e', 'include-mod=aclgraph_dump', '-e', 'no-check=true'],
                   cwd=tree, env=env, check=True)
    wheels = list((tree / 'artifacts').glob('mindstudio_probe-*.whl'))
    name = compatible([wheel.name for wheel in wheels], PROBE, version)
    selected, = [wheel for wheel in wheels if wheel.name == name]
    return selected, GIT_SOURCE + '@' + REVISION


def require_native(path):
    with zipfile.ZipFile(path) as archive:
        if not any(n.startswith('msprobe/lib/aclgraph_dump_ext') and n.endswith('.so') for n in archive.namelist()):
            raise ValueError('msProbe wheel 缺少 aclgraph_dump_ext')


def acquire(folder, spec, package, version):
    if spec.get('wheelhouse') is not None:
        return offline(Path(spec['wheelhouse']), folder, package, version)
    if package == MINDIE:
        return fetch(MINDIE_URL, folder, MINDIE_FILE, MINDIE_SHA), MINDIE_URL
    if spec.get('native'):
        return native_wheel(folder, version)
    url = 'https://pypi.org/pypi/mindstudio-probe/' + quote(version, safe='') + '/json'
    with urlopen(url, timeout=30) as response:
        release = json.load(response)
    files = {f['filename']: f for f in release['urls'] if not f['yanked']}
    name = compatible(files, package, version)
    item = files[name]
    return fetch(item['url'], folder, name, item['digests']['sha256']), item['url']
