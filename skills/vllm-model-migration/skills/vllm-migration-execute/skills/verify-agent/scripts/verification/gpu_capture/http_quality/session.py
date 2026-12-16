"""生成隔离 GPU HTTP 评分服务的观测输入与实际 vLLM 挂点参数。"""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .assets import validate_runtime_files
from ..graph.config import graph_mode
from ..offline.driver import uuid_mapping
from ..record import write_json


def read(path):
    return json.loads(Path(path).read_bytes())


def reference(path):
    return {'path':str(path.resolve()), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def manifest_id(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def prepare(args):
    source = read(args.sample)
    from .batch import validate_cases
    case, policy = validate_cases(source)
    declared = source['model_files']
    files = read(args.runtime_model_files) if args.runtime_model_files else declared
    if manifest_id(declared) != source['model_identity']:
        raise ValueError('原样本的模型身份与声明清单不同')
    validate_runtime_files(declared, files)
    mode = None if args.mode == 'eager' else graph_mode({'compilation_config':{'cudagraph_mode':args.mode}})
    if mode is None and not policy:
        raise ValueError('Eager HTTP 采集需要声明连续批处理')
    uuids = uuid_mapping(args.devices)
    root = args.output.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[8]):
        raise ValueError('采集输出须位于技能目录以外')
    root.mkdir(parents=True, exist_ok=False)
    trace = root/'trace'
    trace.mkdir()
    options = {'devices':args.devices, 'uuids':[u.lower().removeprefix('gpu-') for u in uuids],
               'graph_mode':mode, 'model_files':files, 'model_identity':manifest_id(files), 'inventory':False,
               'preserve_score_on_fallback':True,
               'case':{k:case[k] for k in ('subset','sample_id')}, 'prompt_token_ids':case['prompt_token_ids'],
               'generation_config':case['generation_config'], 'folder':str(trace), 'trace_id':uuid4().hex}
    if policy:
        options['continuous_batching'] = policy
    write_json(root/'options.json', options)
    active = (trace if policy else root) / 'active.json'
    write_json(active, {key:options[key] for key in ('folder','trace_id')})
    module = 'verification.gpu_capture'
    launch = {'sample':reference(args.sample), 'runtime_model_identity':options['model_identity'],
              'extra_sample_files':sorted(declared.keys()-files.keys()),
              'environment':{'GRAPH_HTTP_OPTIONS':str(root/'options.json'), 'VLLM_GPU_COLLECTION_ACTIVE':str(active),
                             'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':','.join(args.devices)},
              'arguments':['--worker-cls',module+'.http_quality.worker.HttpWorker',
                           '--scheduler-cls',module+'.http_quality.worker.HttpScheduler',
                           '--distributed-executor-backend',module+'.offline.executor.CaptureExecutor',
                           '--middleware',module+'.http_quality.middleware.Middleware']}
    if policy:
        configure_batch(launch['arguments'], policy, mode)
    dest = root/'observed-server.json'
    write_json(dest, launch)
    return dest


def configure_batch(arguments, policy, mode):
    module = 'verification.gpu_capture'
    asynchronous = policy['scheduling_mode'] == 'async'
    scheduler = 'AsyncHttpBatch' if asynchronous else 'SyncHttpBatch'
    arguments[3] = module + '.http_quality.worker.' + scheduler
    arguments.extend(['--async-scheduling' if asynchronous else '--no-async-scheduling',
                                '--max-num-seqs', str(policy['max_in_flight']), '--no-enable-prefix-caching'])
    if mode is None:
        arguments.append('--enforce-eager')
