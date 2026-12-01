"""Docker 容器内独立执行的启动监控器，仅依赖目标 Python 标准库。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def process_stamp(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_bytes().rsplit(b')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] in (b'Z', b'X'):
        return None
    return int(fields[19])


def publish(path, record):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        json.dump(record, stream)
    os.replace(stream.name, path)


def supervise(path, nonce, log, argv):
    pid = os.getpid()
    record = {'nonce': nonce, 'pid': pid, 'start_ticks': process_stamp(pid)}
    publish(path, {**record, 'state': 'starting'})
    try:
        with open(log, 'ab', buffering=0) as stream:
            child = subprocess.Popen(argv, stdout=stream, stderr=stream)
    except OSError as error:
        publish(path, {**record, 'state': 'launch_error', 'reason': str(error)})
        return 1
    publish(path, {**record, 'state': 'running'})
    code = child.wait()
    publish(path, {**record, 'state': 'exited', 'returncode': code})
    return code if code >= 0 else 128 - code


def read_record(path, nonce):
    record = json.loads(path.read_text())
    if record['nonce'] != nonce:
        raise ValueError('启动状态与本次身份不匹配')
    return record


def observe(path, nonce):
    try:
        record = read_record(path, nonce)
    except FileNotFoundError:
        return {'state': 'pending'}
    if record['state'] in ('starting', 'running'):
        stamp = process_stamp(record['pid'])
        if stamp is None or stamp != record['start_ticks']:
            # 读取状态与检查 /proc 之间，监控器可能已正常写出退出码并结束。
            record = read_record(path, nonce)
            if record['state'] in ('starting', 'running'):
                return {'state': 'lost'}
    return record


if __name__ == '__main__':
    action, nonce, log, *command = sys.argv[1:]
    status_path = Path(log + '.status.json')
    if action == 'launch':
        sys.exit(supervise(status_path, nonce, log, command))
    if action == 'probe':
        print(json.dumps(observe(status_path, nonce)))
    else:
        sys.exit('未知启动监控操作')
