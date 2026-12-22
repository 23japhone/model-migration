"""服务链路问题定界：接入 three-step-demarcation，对异常请求做三步定界。

diagnosis 模块负责「精度问题分析」里的问题定位；本文件是其中的「服务定界」——
给定一条异常请求（badcase）和服务端点，调 three-step-demarcation 出九类结论。
"""

import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.dont_write_bytecode = True
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[4] / "scripts"))
from skill_paths import skill_root as release_skill  # noqa: E402

import json
import os
import signal
from pathlib import Path
import hashlib
import subprocess
import sys
from time import monotonic
import uuid


def _demarcation_cli():
    """three-step-demarcation 的公开入口。"""
    return release_skill('three-step-demarcation') / 'scripts' / 'demarcation.py'


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8192), b''):
            digest.update(chunk)
    return digest.hexdigest()


def demarcate(service, badcase, work_root, run_id, timeout=120, *, observation=None, automatic=False):
    """对一条异常请求做三步定界。

    service: {'endpoint', 'model'}；badcase: {'path', 'sha256'}（异常请求引用）。
    返回 (code, receipt)；receipt 为 three-step-demarcation 的 manifest（含 conclusions.demarcation）。
    """
    started = monotonic()
    request = {'schema_version': '1.0', 'service': service, 'badcase': badcase,
               'render_mode': 'auto', 'timeout_seconds': timeout}
    if observation is not None:
        request['observation'] = observation
    req_dir = Path(work_root) / run_id / 'diagnosis'
    req_dir.mkdir(parents=True, exist_ok=True)
    req_path = req_dir / (uuid.uuid4().hex + '.request.json')
    req_path.write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')

    args = [sys.executable, '-B', str(_demarcation_cli()),
            '--request', str(req_path), '--work-root', str(work_root), '--run-id', run_id]
    try:
        proc = (_automatic_child(args, timeout - (monotonic() - started)) if automatic
                else subprocess.run(args, capture_output=True, text=True, timeout=timeout))
    except subprocess.TimeoutExpired:
        return 1, {'status': 'failed', 'diagnostic': {'type': 'TimeoutExpired', 'message': '定界超时'}}
    try:
        receipt = json.loads(proc.stdout) if proc.stdout.strip() else {}
        if not isinstance(receipt, dict):
            raise ValueError('定界未交付 JSON 对象')
        if receipt.get('report_path') and (receipt.get('inputs') != request
                or receipt.get('task_id') != 'three-step-demarcation' or receipt.get('run_id') != run_id
                or receipt.get('operation') != 'run'):
            raise ValueError('定界回执与委托身份不符')
    except ValueError as error:
        receipt = {'status': 'failed', 'diagnostic': {'type': 'InvalidReceipt', 'message': str(error)}}
    return proc.returncode, receipt


def demarcate_anomaly(anomaly, work_root, run_id, timeout=120):
    """对一条异常样本做三步定界；anomaly 含 request（内联）与 service。"""
    source = anomaly.get('observation')
    if source is not None:
        from alignment.evidence import bound
        if bound(source['request']) != anomaly['request']:
            raise ValueError('原始 HTTP 请求与待重放请求不一致')
    folder = Path(work_root) / run_id / 'diagnosis' / 'badcases'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid.uuid4().hex + '.json')
    path.write_text(json.dumps(anomaly['request'], ensure_ascii=False), encoding='utf-8')
    badcase = {'path': str(path), 'sha256': _sha256(path)}
    observation = anomaly.get('observation', {}).get('response')
    return demarcate(anomaly['service'], badcase, work_root, run_id, timeout,
                     observation=observation, automatic=True)


def _signal_child(process, signum):
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signum)
        else:
            process.send_signal(signum)
    except ProcessLookupError:
        pass


def _close_child(process):
    _signal_child(process, signal.SIGTERM)
    try:
        process.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        _signal_child(process, signal.SIGKILL)
        try:
            process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            process.stdout.close()
            process.stderr.close()


def _automatic_child(args, timeout):
    if timeout <= 0:
        raise subprocess.TimeoutExpired(args, timeout)
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=os.name == 'posix')
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        previous = {signum: signal.signal(signum, signal.SIG_IGN)
                    for signum in (signal.SIGINT, signal.SIGTERM)}
        try:
            _close_child(process)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
        raise
    return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
