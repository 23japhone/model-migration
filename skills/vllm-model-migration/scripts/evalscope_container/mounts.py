"""同路径绑定评测输入与任务输出，保留更窄的只读挂载及官方模型快照。"""
import csv
import io
from pathlib import Path

from model_cache import repository_root
from skill_paths import plugin_root


def path_for_mount(value):
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('EvalScope 容器挂载必须使用绝对规范路径')
    protected = ('/dev', '/proc', '/sys', '/run', '/var/run', '/var/lib/docker', '/etc', '/bin', '/sbin',
                 '/lib', '/lib64', '/usr/bin', '/usr/sbin', '/usr/lib', '/usr/lib64',
                 '/usr/local/bin', '/usr/local/lib', '/opt/evalscope-build')
    for item in protected:
        p = Path(item)
        if path.is_relative_to(p) or p.is_relative_to(path):
            raise ValueError('EvalScope 容器不能挂载宿主设备、Docker 或系统控制目录')
    if path.name == 'docker.sock' or not (path.is_file() or path.is_dir()):
        raise ValueError('EvalScope 容器只允许挂载已存在的普通文件或目录：' + str(path))
    if path.resolve() != path:
        raise ValueError('EvalScope 容器挂载路径经过链接重定向：' + str(path))
    return path


def input_paths(read):
    for value in read:
        path = path_for_mount(value)
        yield path
        repo = repository_root(path)
        if repo and (repo / 'blobs').exists():
            yield path_for_mount(repo / 'blobs')


def mount_option(path, readonly):
    # Docker 以 CSV 解读 --mount，逐字段转义支持逗号、空格和双引号。
    fields = ['type=bind', 'src=' + str(path), 'dst=' + str(path)]
    if readonly:
        fields.append('readonly')
    stream = io.StringIO()
    csv.writer(stream).writerow(fields)
    return stream.getvalue().rstrip('\r\n')


def mount_modes(read, write):
    skill = plugin_root()
    modes = {path: True for path in input_paths(read)}
    modes[skill] = True
    for raw in write:
        path = path_for_mount(raw)
        if skill.is_relative_to(path):
            raise ValueError('EvalScope 输出挂载与 Skill 或只读输入冲突')
        if any(path.is_relative_to(parent) for parent, readonly in modes.items() if readonly):
            raise ValueError('EvalScope 输出位于只读输入内')
        modes[path] = False
    return modes


def protect_executable(executable, modes):
    executable = Path(executable)
    if not executable.is_absolute():
        return
    targets = [executable]
    base = executable.parent.parent
    if executable.parent.name == 'bin' and base not in (Path('/'), Path('/usr'), Path('/usr/local')):
        targets.append(base)
    for target in targets:
        if any(target.is_relative_to(path) or path.is_relative_to(target) for path in modes):
            raise ValueError('EvalScope 容器挂载遮盖已绑定的解释器或入口')


def arguments(read, write, cwd, executable):
    modes = mount_modes(read, write)
    if cwd is not None:
        directory = path_for_mount(cwd)
        if not directory.is_dir():
            raise ValueError('EvalScope 工作目录必须是已存在的目录')
        if not any(directory.is_relative_to(path) for path in modes):
            modes[directory] = True
    protect_executable(executable, modes)
    argv = []
    mounted = {}
    for path, mode in sorted(modes.items(), key=lambda item: (len(item[0].parts), str(item[0]))):
        parent_modes = [value for parent, value in mounted.items() if path.is_relative_to(parent)]
        if not parent_modes or parent_modes[-1] != mode:
            argv.extend(['--mount', mount_option(path, mode)])
            mounted[path] = mode
    return argv
