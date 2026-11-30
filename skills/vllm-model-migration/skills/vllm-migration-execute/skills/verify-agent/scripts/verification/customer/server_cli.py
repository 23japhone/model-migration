"""供目标镜像内运行。通过实际 API server 的 --help 枚举原生解析器选项。"""
import argparse
import json
import runpy
import sys


def capture():
    def emit(parser, file=None):
        flags = sorted({flag for action in parser._actions for flag in action.option_strings if flag.startswith('--')})
        if '--model' in flags and '--port' in flags:
            print('VLLM_SERVER_ARGUMENTS=' + json.dumps(flags))
        raise SystemExit(0)
    argparse.ArgumentParser.print_help = emit
    sys.argv = ['api_server', '--help']
    runpy.run_module('vllm.entrypoints.openai.api_server', run_name='__main__')


if __name__ == '__main__':
    capture()
