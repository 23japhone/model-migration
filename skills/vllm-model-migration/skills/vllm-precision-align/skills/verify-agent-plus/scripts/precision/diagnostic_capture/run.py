"""使用原生 EvalScope 重放已选题目，并将保留服务的采集绑定到对应预测。"""

from .. import contract
from ..evidence import begin, bound, finish, record, write
from ..inputs import collect
from ..quality.protocol import check_assets, ref, subset_assets
from ..quality.run import ERRORS
from ..runtime import service
from ..token_run.capture import session
from ..token_run.measurement import measure_case
from ..token_run.workload import WorkloadChanged
from ..token_run.run import prepare
from . import reproduction
from .request import inputs, worker_plan

ACTION = 'npu-cpu-capture'


class OutputConflict(ValueError):
    pass


def source_inputs(parent, request):
    diag, native, case, first = inputs(request)
    runtime = collect(native['measurement'])
    assets = subset_assets(native)
    try:
        contract.check_output(parent,runtime['protected']+[a['path'] for a in assets.values()])
    except ValueError as error:
        raise OutputConflict(str(error)) from error
    check_assets(native['protocol'], runtime['identity']['model_files'], assets)
    model = diag['model']
    actual = runtime['handoff']['model']
    if any(model[k] != actual[k] for k in ('root','files')) or set(model['weight_files']) != set(actual['weight_files']):
        raise ValueError('NPU 采集时的实际权重与第三层诊断不同')
    return diag,native,case,first,runtime,assets


def capture(attempt, request, sources):
    diag,native,case,first,runtime,assets = sources
    prepared = prepare(native,runtime,assets,attempt,first)
    plan = worker_plan(request,diag,runtime,prepared['before'])
    path = attempt/'worker-plan.json'
    write(path,plan)
    folder = attempt/'replay'
    folder.mkdir()
    selected = {**case,'tensor_plan':ref(path),'diagnostic_capture':True}
    if 'prediction_batch' in diag['npu_replay']:
        selected['prediction_batch'] = diag['npu_replay']['prediction_batch']
        if 'original_batch' not in prepared['tasks'][case['subset']]:
            raise ValueError('缺少与第二层相同的首轮批次来源')
    subset = case['subset']
    with session(folder,prepared['raw']) as lease:
        receipt, review = measure_case(folder,native,lease,selected,prepared['tasks'][subset],
                                       prepared['ids'][subset][case['sample_id']])
    after = service.snapshot(runtime,native['measurement'],attempt,'after')
    if prepared['before'] != after or collect(native['measurement'])['identity'] != runtime['identity'] or assets != subset_assets(native):
        raise ValueError('采集期间 NPU 服务、权重或输入数据发生变化')
    sealed = bound(receipt)
    if (sealed['source'],sealed['sample_key'],sealed['plan']['sha256']) != (prepared['raw'],case['sample_id'],ref(path)['sha256']):
        raise ValueError('采集租约未绑定本次 NPU 服务、样本和 worker 计划')
    source = sealed['tensor_bundle']
    worker = bound(source)
    keys = ('level','targets','diagnostic_request','position','case')
    if worker['format'] != 'npu-cpu-worker-capture-v1' or any(worker[k]!=plan[k] for k in keys):
        raise ValueError('worker 回执与本次诊断身份不一致')
    return worker,{'worker_capture':source,'source_receipt':receipt,'replay_review':review}


def terminal_capture(attempt, manifest, sources, worker, evidence):
    diag = sources[0]
    if worker.get('replay_status') == 'not_reproduced':
        result = {'status':'not_reproduced','reason':'重放的实际前文或生成长度与首差不同',
                  'position':diag['position'],'original':diag['predictions']['npu']}
    else:
        result = reproduction.compare(attempt,diag,worker)
    if result['status'] == 'reproduced' and ('graph_trace' in worker or 'original_graph_trace' in diag['npu_replay']):
        from .graph import compare as replay_graph
        result = replay_graph(result, diag, worker)
    manifest['reproduction'] = {**result,'capture':evidence['worker_capture']}
    manifest['evidence'].update({k:evidence[k] for k in ('worker_capture','source_receipt')})
    if result['status'] != 'reproduced':
        manifest['diagnostic'] = {'type':'PredictionNotReproduced','message':'目标步 NPU 预测未复现'}
        return finish(manifest,'failed')
    path = attempt/'npu-cpu-capture.json'
    worker = dict(worker)
    worker.pop('evidence_kind', None)
    deployment = diag.get('npu_replay',{}).get('diagnostic_capture_deployment') or diag['model']['deployment']
    write(path, {**worker, **evidence, 'format':'npu-cpu-capture-v1', 'deployment':deployment,
                 'reproduction':manifest['reproduction']})
    manifest['evidence']['capture'] = ref(path)
    manifest['conclusions']['evaluation_validity'] = 'pass'
    return finish(manifest,'completed')


def run(request, parent, run_id):
    try:
        sources = source_inputs(parent,request)
    except OutputConflict:
        raise
    except (*ERRORS, IndexError, AttributeError) as error:
        # 对无效请求也保留独立的失败回执。
        diag_ref = request['diagnostic_request']
        protected = [diag_ref['path']]
        try:
            model_root = bound(diag_ref).get('model',{}).get('root')
            if isinstance(model_root,str):
                protected.append(model_root)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        contract.check_output(parent,protected)
        attempt, manifest = begin(parent,request,run_id,ACTION)
        manifest['diagnostic'] = {'type':type(error).__name__,'message':str(error)}
        return finish(manifest,'blocked')
    attempt, manifest = begin(parent,request,run_id,ACTION)
    try:
        worker, evidence = capture(attempt,request,sources)
        return terminal_capture(attempt,manifest,sources,worker,evidence)
    except WorkloadChanged as error:
        manifest['reproduction'] = {'status':'not_reproduced', 'batch_replay':ref(attempt/'replay'/'batch-replay.json')}
        manifest['diagnostic'] = {'type':'WorkloadChanged','message':str(error)}
        return finish(manifest,'failed')
    except (*ERRORS, IndexError, AttributeError, KeyboardInterrupt) as error:
        manifest['diagnostic'] = {'type':type(error).__name__,'message':str(error)}
        return finish(manifest,'failed')


def command(args, raw):
    from ..runtime.process import handling_signals
    from .request import validate
    validate(raw)
    parent = contract.output_parent(args.work_root,args.run_id)
    if args.plan:
        return 0,record(raw,args.run_id,ACTION,'not_run')
    with handling_signals():
        return run(raw,parent,args.run_id)
