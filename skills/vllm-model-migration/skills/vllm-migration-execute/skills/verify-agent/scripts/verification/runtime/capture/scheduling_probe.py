"""在最终载体用实际服务解释器观察同步开关，失败只影响可证明的采集能力。"""
import json
import os
from pathlib import Path

from ...customer import server_cli
from ...evidence import safe_text
from .. import execution


def inspect_switch(request, resource, attempt):
    runtime = request['runtime']
    try:
        output = execution.execute(execution.prefix(request, resource),
                                   ['-B', '-c', Path(server_cli.__file__).read_text()],
                                   attempt / 'token-scheduling-cli', timeout=30,
                                   env={**os.environ, **runtime['env']}, cwd=runtime.get('cwd')
                                   if resource['kind'] == 'process' else None)
        marker = 'VLLM_SERVER_ARGUMENTS='
        row, = [line[len(marker):] for line in output.splitlines() if line.startswith(marker)]
        flags = json.loads(row)
        if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
            raise ValueError('目标 CLI 探针未返回参数清单')
    except (OSError, RuntimeError, ValueError) as error:
        if isinstance(error.__cause__, KeyboardInterrupt):
            raise KeyboardInterrupt('同步调度探针取消') from error
        return {'status': 'unknown', 'reason': safe_text(error)}
    return {'status': 'supported' if '--no-async-scheduling' in flags else 'unsupported'}
