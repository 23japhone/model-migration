"""为原生评测的各次子进程选择环境，限定其资产、配置、缓存与输出。"""
from contextlib import nullcontext
from pathlib import Path
import subprocess

from ...evidence import bound, decode, load, sha256, verify_files, write
from ..process import execute
from evalscope_container import job


def probe_job(measurement, argv, inputs, attempt, extra=()):
    evaluator = measurement['evaluator']
    if 'runtime' not in evaluator:
        return nullcontext(argv)
    reads = [evaluator['config']['path'], measurement['dataset']['path'], inputs['asset']['path'],
             inputs['handoff']['model']['root'], *extra, *attempt.iterdir()]
    return job(evaluator['runtime'], argv, read=reads, write=[attempt], cwd=attempt)


def native_job(measurement, argv, config, output, cache):
    evaluator = measurement['evaluator']
    if 'runtime' not in evaluator:
        return nullcontext(argv)
    from ...inputs import deployment
    asset = bound(measurement['dataset'])['asset']
    _, _, handoff = deployment(measurement['deployment'], baseline_mode=True)
    reads = [config, asset['path'], handoff['model']['root']]
    for folder in (output, cache):
        folder.mkdir(parents=True, exist_ok=True)
    env = {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'HF_DATASETS_CACHE': str(cache)}
    return job(evaluator['runtime'], argv, read=reads, write=[output, cache], cwd=output, env=env)


def verify_sources(evaluator, files, attempt):
    """原生包的绝对路径属于生成索引的解释器；只归档可在主机重读的凭据。"""
    if 'runtime' not in evaluator:
        verify_files(files)
        return {}
    if not files:
        raise ValueError('缺少镜像内 EvalScope 源码清单')
    index = attempt / 'evaluator-source-hashes.json'
    write(index, files)
    entry = Path(__file__).with_name('entry.py')
    argv = [evaluator['python'], '-I', '-B', str(entry), 'verify-sources', str(index)]
    with job(evaluator['runtime'], argv, read=[index]) as command:
        result = execute(command, attempt / 'source-verification', 60)
    proof = attempt / 'evaluator-source-verification.json'
    write(proof, {'runtime': evaluator['runtime'], 'index_sha256': sha256(index), 'process': result})
    return {str(path): sha256(path) for path in (index, proof)}


def catalog_operation(request):
    if 'dataset_manifest' not in request and not Path(request['dataset']['path']).exists():
        return 'catalog-missing-data'
    if not request.get('metadata_only') and not Path(request['model_path']).is_dir():
        raise ValueError('原生 tokenizer 检查缺少宿主机模型目录')
    return 'catalog'


def container_catalog(request, source, protected, output):
    from task_assets.store import ENV, directory
    attempt = output.parent
    reads = [source, *[path for path in protected if path.exists()]]
    writes = [attempt]
    env = {}
    cache = directory()
    if cache is not None:
        writes.append(cache)
        env[ENV] = str(cache)
    entry = Path(__file__).with_name('entry.py')
    argv = [request['evaluator_python'], '-I', '-B', str(entry), catalog_operation(request), str(source), str(output)]
    with job(request['runtime'], argv, read=reads, write=writes, cwd=attempt, env=env) as command:
        execute(command, attempt / 'catalog-process', 14400)
    result = load(output)
    if result['inputs'] != request:
        raise ValueError('catalog 输出未绑定本次请求或镜像')
    return result


def read_expected_config(evaluator):
    from .configuration import load_config
    source = evaluator['config']
    path = Path(source['path'])
    if 'runtime' not in evaluator or path.suffix == '.json':
        return load_config(path)
    entry = Path(__file__).with_name('entry.py')
    argv = [evaluator['python'], '-I', '-B', str(entry), 'read-config', str(path)]
    with job(evaluator['runtime'], argv, read=[path]) as command:
        result = subprocess.run(command, check=True, timeout=60, capture_output=True)
    if sha256(path) != source['sha256']:
        raise ValueError('读取期望配置期间内容身份发生变化')
    return decode(result.stdout)
