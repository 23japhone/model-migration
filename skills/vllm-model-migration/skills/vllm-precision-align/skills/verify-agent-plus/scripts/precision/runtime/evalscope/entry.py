"""独立评测解释器入口；分析和计划不加载本入口。"""
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main(argv):
    from precision.evidence import load
    if argv[0] in ('catalog', 'catalog-missing-data'):
        from precision.runtime.evalscope.catalog import archive
        archive(argv[1], argv[2], missing_data=argv[0] == 'catalog-missing-data')
    elif argv[0] == 'read-config':
        from precision.runtime.evalscope.configuration import load_config
        print(json.dumps(load_config(argv[1]), ensure_ascii=False, allow_nan=False))
    elif argv[0] == 'verify-sources':
        from precision.evidence import verify_files
        verify_files(load(argv[1]))
    elif argv[0] == 'preflight':
        from precision.runtime.evalscope.data import inspect
        inspect(load(argv[1]), argv[2])
    elif argv[0] == 'probe':
        from precision.runtime.evalscope.probe import freeze
        freeze(load(argv[1]), argv[2])
    elif argv[0] == 'run':
        from precision.runtime.evalscope.configuration import native_config
        from evalscope import run_task
        config = load(argv[1])
        if len(argv) > 2 and argv[2] == 'graph':
            from precision.runtime.evalscope.graph import sample_headers
            with sample_headers(config['api_url']):
                run_task(native_config(config))
        else:
            run_task(native_config(config))
    else:
        raise ValueError('未知评测操作')


if __name__ == '__main__':
    main(sys.argv[1:])
