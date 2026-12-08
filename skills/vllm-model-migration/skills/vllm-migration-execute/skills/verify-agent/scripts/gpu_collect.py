#!/usr/bin/env python3
"""客户在本机 CUDA/vLLM 环境运行的预测与定点张量采集入口。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from verification.gpu_capture.offline.request import devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True, help='GPU Token 请求或 tensor-plan-v1 原件')
    parser.add_argument('--model', type=Path, required=True, help='已有本地模型目录')
    parser.add_argument('--devices', type=devices, required=True, help='按 TP rank 排序的 nvidia-smi 物理 GPU 编号')
    parser.add_argument('--output', type=Path, required=True, help='技能目录外的新目录')
    parser.add_argument('--model-files', type=Path, help='第三遍使用的首轮文件摘要映射或第二遍请求')
    parser.add_argument('--engine-config', type=Path, help='GPU 推理精度、容量及可选 CUDA 图 compilation_config JSON')
    parser.add_argument('--debug-wheelhouse', type=Path, help='离线调试包目录，含 wheel 及 SHA256SUMS')
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    skill = script_dir.parents[4]
    if args.output.resolve().is_relative_to(skill) or args.output.resolve().is_relative_to(args.model.resolve()):
        parser.error('采集输出必须位于技能和模型目录以外')
    shared = str(skill/'scripts')
    sys.path.insert(0,shared)
    os.environ['PYTHONPATH'] = os.pathsep.join([str(script_dir),shared,os.environ.get('PYTHONPATH','')])
    try:
        from verification.gpu_capture.offline.driver import run
        path, complete = run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        print(json.dumps({'status':'failed','error':str(error)},ensure_ascii=False),file=sys.stderr)
        return 1
    print(json.dumps({'status':'complete' if complete else 'incomplete',
                      'result':{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}},ensure_ascii=False))
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
