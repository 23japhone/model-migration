"""在客户 GPU 主机的独立 vLLM 引擎中逐题重放，并汇总各 rank 返回的证据。"""
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from ...runtime.capture.adapters.alignment.linear_inventory import combine
from ...runtime.capture.adapters.alignment.plan import validate, validate_topology
from ..graph.config import graph_mode
from ..record import write_json
from .package import ref as reference, seal_tensor, seal_token, topology
from .request import cases, file_backed_loader, hex_digest, replay_generation, sampling


def uuid_mapping(devices):
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'], text=True)
    mapping = dict([v.strip() for v in row.split(',')] for row in raw.splitlines())
    uuids = [mapping[d] for d in devices]
    if len(set(uuids)) != len(devices) or not all(uid.startswith('GPU-') for uid in uuids):
        raise ValueError('nvidia-smi 未提供所选物理 GPU 的唯一 UUID')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        allowed = [mapping.get(d,d) for d in visible.split(',')]
        if any(uid not in allowed for uid in uuids):
            raise ValueError('所选 GPU 超出本进程的 CUDA_VISIBLE_DEVICES')
    return uuids


def engine(model, devices, config):
    file_backed_loader(config.get('load_format','auto'))
    from vllm import LLM
    allowed = {'dtype','quantization','max_model_len','max_num_batched_tokens','gpu_memory_utilization',
               'attention_backend','compilation_config','generation_config','seed','trust_remote_code','enable_chunked_prefill','load_format','continuous_batching'}
    if set(config) - allowed:
        raise ValueError('--engine-config 包含未支持的字段：' + ','.join(sorted(set(config)-allowed)))
    batch = config.get('continuous_batching')
    if 'continuous_batching' in config:
        from .workload import scheduler_options
        scheduling = scheduler_options(batch)
    else:
        scheduling = {'async_scheduling': False, 'max_num_seqs': 1, 'scheduler_cls': 'verification.gpu_capture.offline.scheduler.CaptureScheduler'}
    return LLM(model=str(model),tensor_parallel_size=len(devices), enforce_eager=graph_mode(config) is None, **scheduling,
               distributed_executor_backend='verification.gpu_capture.offline.executor.CaptureExecutor',enable_prefix_caching=False,
               worker_extension_cls='verification.gpu_capture.offline.extension.CaptureExtension', **{k:v for k,v in config.items() if k != 'continuous_batching'})


def rank_set(replies, devices):
    from .w8a8 import merge
    results = sorted(replies,key=lambda r:r['rank'])
    if [r['rank'] for r in results] != list(range(len(devices))):
        raise ValueError('GPU 采集接口未确认全部 rank')
    versions = results[0]['versions']
    if any(row['versions'] != versions for row in results):
        raise ValueError('GPU 各 rank 实际运行时版本不同')
    return {'versions':versions, 'gpu_engine':merge([row['gpu_engine'] for row in results])}


def replay(llm, active, options, params):
    from vllm import SamplingParams
    frozen = SamplingParams.from_optional(**params)
    write_json(active, {k:options[k] for k in ('folder','trace_id')})
    try:
        try:
            ready = llm.collective_rpc('gpu_capture_arm',args=(options,))
            actual = rank_set(ready,options['devices'])
            frozen_engine = (options.get('plan') or {}).get('gpu_engine')
            if frozen_engine is not None and actual['gpu_engine'] != frozen_engine:
                raise ValueError('GPU 实际配置或 rank 布局与第二遍不同')
            result, = llm.generate({'prompt_token_ids':options['prompt_token_ids']}, frozen, use_tqdm=False)
            done = llm.collective_rpc('gpu_capture_disarm')
        except Exception as error:
            llm.collective_rpc('gpu_capture_cancel')
            # The EngineCore utility channel rethrows worker errors as plain Exception.
            raise RuntimeError(str(error)) from error
        if sorted(done) != list(range(len(options['devices']))):
            raise ValueError('GPU 采集结束时缺少 rank')
        return actual,result
    finally:
        active.unlink(missing_ok=True)


def write_inventory(root, folder, opt, versions):
    paths = [folder/f'rank-{r}'/'inventory.json' for r in range(len(opt['devices']))]
    if not versions or not all(p.is_file() for p in paths):
        return None
    calls, gaps = combine([json.loads(p.read_bytes()) for p in paths])
    path = root/'tensor-inventory.json'
    write_json(path, {'format':'tensor-inventory-v1','hardware':'gpu','topology':topology(opt),
                      'model_identity':opt['model_identity'],'versions':versions, 'calls':calls,'uncovered':gaps})
    return reference(path,root)


def collect_case(llm, active, folder, options, row, generation):
    prompt = row['prompt_token_ids']
    if not isinstance(prompt,list) or not prompt or any(type(i) is not int or i < 0 for i in prompt):
        raise ValueError('指定题目缺少冻结的非空 prompt_token_ids')
    case = {k:row[k] for k in ('subset','sample_id')}
    opt = {**options, 'case':case, 'prompt_token_ids':prompt,'trace_id':uuid4().hex,'folder':str(folder)}
    params = sampling(row.get('generation_config',generation))
    actual,reply = replay(llm,active,opt,params)
    if opt.get('plan'):
        return seal_tensor(folder,{**opt,**actual},reply)
    record = {**seal_token(folder,opt,reply), 'gpu_engine':actual['gpu_engine'], 'workload_mode':'single_request'}
    path = folder/'token-record.json'
    write_json(path, record)
    review = {**case, 'hardware':'gpu',
              'quality_report_sha256':opt['quality_report_sha256'],'record_sha256':reference(path,folder)['sha256'],
              'status':'unavailable','reason':'GPU 独立重放未运行原生数据集评分器'}
    write_json(folder/'review.json',review)
    return opt, actual['versions']


def batch_config(args, rows, tensor):
    config = json.loads(args.engine_config.read_bytes()) if args.engine_config else {}
    if 'continuous_batching' in config:
        from .workload import companions, scheduler_options
        policy = config['continuous_batching']
        scheduler_options(policy)
        if tensor or len(rows) + len(companions(policy)) < 2:
            raise ValueError('GPU 混批预测需要至少两个冻结的 Token 采集请求')
    return config


def run(args):
    root = args.output.resolve()
    request_bytes = args.request.read_bytes()
    req = json.loads(request_bytes)
    rows = cases(req)
    tensor = req['format'] == 'tensor-plan-v1'
    files = json.loads(args.model_files.read_bytes()) if args.model_files else req.get('model_files')
    if isinstance(files,dict) and files.get('format') == 'gpu-token-collection-request-v1':
        if tensor:
            rows[0]['generation_config'] = replay_generation(req,files)
        files = files['model_files']
    if not files or not hex_digest(req['model_identity']):
        raise ValueError('需要首轮完整 model_files 文件清单及 model_identity')
    if tensor:
        validate(req,'gpu')
        validate_topology(req,'gpu',args.devices)
    elif files != req.get('model_files'):
        raise ValueError('GPU 首轮请求与本地文件清单不同')
    config = batch_config(args, rows, tensor)
    raw_ids = uuid_mapping(args.devices)
    root.mkdir(parents=True, exist_ok=False)
    source = root/'request.json'
    source.write_bytes(request_bytes)
    active = root/'active.json'
    os.environ.update(CUDA_VISIBLE_DEVICES=','.join(args.devices), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      VLLM_GPU_COLLECTION_ACTIVE=str(active))
    mode = graph_mode(config, tensor)
    if tensor:
        from ...debug_tools.deployment import gpu_prepare
        gpu_prepare(req, getattr(args, 'debug_wheelhouse', None), root)
    llm = engine(args.model.resolve(strict=True),args.devices,config)
    try:
        binding = json.loads((root/'executor.json').read_bytes())
        if binding != {'output_rank':0,'world_size':len(args.devices)}:
            raise ValueError('当前 GPU 执行器未确认单机纯 TP 的输出 rank 0')
        if 'continuous_batching' in config:
            from .workload import collect_group
            return collect_group(llm, root, source, req, args.devices, raw_ids, files, rows, mode, config['continuous_batching'])
        return collect(llm,root,source,req,args.devices,raw_ids,files,rows,tensor,mode)
    finally:
        llm.llm_engine.engine_core.shutdown()


def collect(llm, root, source, req, devices, raw_ids, files, rows, tensor, mode):
    active = root/'active.json'
    opt = {'devices':devices,'uuids':[d.lower().removeprefix('gpu-') for d in raw_ids],
           'model_files':files,'graph_mode':mode,'model_identity':req['model_identity']}
    if tensor:
        return collect_case(llm,active,root,{**opt,'plan':req,'plan_sha256':reference(source,root)['sha256']},rows[0],{})
    opt['quality_report_sha256'] = req['quality_report_sha256']
    return collect_tokens(llm,root,active,source,opt,rows,req.get('generation_config',{}))


def collect_tokens(llm, root, active, source, options, rows, generation):
    entries = []
    errors = []
    inventory = None
    for index,row in enumerate(rows):
        folder = root/f'case-{index}'
        folder.mkdir()
        try:
            opt,versions = collect_case(llm,active,folder,{**options,'inventory':inventory is None and options.get('graph_mode') is None},row,generation)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            errors.append({**{k:row[k] for k in ('subset','sample_id')}, 'error':str(error)})
            continue
        if inventory is None:
            inventory = write_inventory(root,folder,opt,versions)
        entries.append({**opt['case'],'record':reference(folder/'token-record.json',root),
                        'review':reference(folder/'review.json',root)})
    if errors:
        write_json(root/'collection-errors.json',errors)
    if not entries:
        return root/'collection-errors.json',False
    path = root/'token-bundle.json'
    bundle = {'format':'token-prediction-bundle-v1','hardware':'gpu','source':reference(source,root),
              'quality_report_sha256':options['quality_report_sha256'],'cases':entries}
    if inventory:
        bundle['inventory'] = inventory
    write_json(path,bundle)
    return path,not errors
