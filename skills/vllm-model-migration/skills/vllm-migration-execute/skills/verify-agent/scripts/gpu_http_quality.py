#!/usr/bin/env python3
"""为独立原生 EvalScope 单题 GPU 图评分准备服务挂点或封存实测结果。"""
import argparse
import json
from pathlib import Path
import sys

from verification.gpu_capture.offline.request import devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='action', required=True)
    setup = modes.add_parser('prepare')
    setup.add_argument('--devices', required=True, type=devices)
    setup.add_argument('--mode', required=True, choices=['eager', 'FULL', 'PIECEWISE'])
    setup.add_argument('--output', required=True, type=Path)
    setup.add_argument('--runtime-model-files', type=Path, help='当前 GPU 目录的相对文件名至 SHA256 映射')
    check = modes.add_parser('seal')
    check.add_argument('--capture', required=True, type=Path)
    check.add_argument('--evalscope', required=True, type=Path)
    check.add_argument('--dataset', required=True)
    check.add_argument('--subset', required=True)
    check.add_argument('--index', required=True, type=int)
    check.add_argument('--metric', required=True)
    for command in (setup, check):
        command.add_argument('--sample', required=True, type=Path)
    args = parser.parse_args()
    try:
        from verification.gpu_capture.http_quality.session import prepare, reference
        from verification.gpu_capture.http_quality.seal import seal
        dest = prepare(args) if args.action == 'prepare' else seal(args)
        print(json.dumps(reference(dest), ensure_ascii=False))
    except (OSError, ValueError, KeyError, IndexError, ImportError, RuntimeError, TypeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
