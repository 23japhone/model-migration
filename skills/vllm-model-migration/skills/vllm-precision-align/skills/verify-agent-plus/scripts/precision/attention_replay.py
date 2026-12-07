"""固定输入的实机专项；持有公开采集租约，交由比较 Skill 离线复算。"""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit
from uuid import uuid4

from . import contract
from .evidence import bound, load, write
from .inputs import canonical, checked_model_file, deployment
from .quality.protocol import ref
from .token_run.capture import TokenSchedulingBlocked, invoke, session


def validate(request):
    contract.object_fields(request, ('deployment','prompt','output_index'))
    contract.reference(request['deployment'])
    prompt = request['prompt']
    text = isinstance(prompt,str) and bool(prompt.strip())
    tokens = isinstance(prompt,list) and bool(prompt) and all(type(t) is int and t >= 0 for t in prompt)
    if not (text or tokens) or type(request['output_index']) is not int or request['output_index'] < 0:
        raise ValueError('需要固定文本或 token ID 列表，以及从零开始的目标输出序号')


def generate(folder, inputs, payload, trace=None):
    folder.mkdir()
    endpoint = urlsplit(inputs['service']['endpoint'])
    cls = {'https':http.client.HTTPSConnection,'http':http.client.HTTPConnection}[endpoint.scheme]
    headers = {'Content-Type':'application/json'}
    if trace is not None:
        headers['X-Precision-Trace'] = trace
    if inputs.get('api_key_env'):
        headers['Authorization'] = 'Bearer '+os.environ[inputs['api_key_env']]
    body = json.dumps(payload,ensure_ascii=False).encode()
    path = folder/'request.json'
    path.write_bytes(body)
    conn = cls(endpoint.hostname, endpoint.port, timeout=inputs['service']['timeout_seconds'])
    try:
        conn.request('POST','/v1/completions',body=body,headers=headers)
        response = conn.getresponse()
        dest = folder/'response.json'
        dest.write_bytes(response.read())
        if response.status != 200:
            raise ValueError(f'实机请求 HTTP {response.status}，见 {dest}')
    finally:
        conn.close()
    reply = load(dest)
    if reply['model'] != payload['model']:
        raise ValueError('服务返回的模型身份不同')
    choice, = reply['choices']
    return choice, {'request':ref(path),'response':ref(dest)}


def prepare(request):
    _, raw, handoff = deployment(request['deployment'])
    source = raw['inputs']
    model = handoff['model']
    if not model['weight_files'] or not set(model['weight_files']) <= set(model['files']):
        raise ValueError('模型缺少绑定的权重')
    for name, digest in model['files'].items():
        checked_model_file(model['root'],name,digest)
    member, = bound(handoff['device_mapping'])['devices']
    if member['visible_index'] != 0:
        raise ValueError('需要单卡 rank 0 的部署')
    report = bound(request['deployment'])
    origin = report['inputs']['source'] if report.get('operation') == 'review' else request['deployment']
    return origin, source, canonical(model['files']), str(member['physical_id'])


def capture(folder, request, origin, inputs, identity, device):
    idx = request['output_index']
    payload = {'model':inputs['model']['name'],'prompt':request['prompt'],'temperature':0,
               'max_tokens':idx+1,'n':1,'return_token_ids':True,'stream':False}
    invoke(folder, {'operation':'check','source':origin,'profile':'attention_replay'})
    with session(folder,origin) as lease:
        baseline, control = generate(folder/'control',inputs,payload)
        if len(baseline['token_ids']) <= idx:
            raise ValueError('对照请求在目标步之前结束')
        prompt = baseline['prompt_token_ids']
        plan = {'format':'qwen3-attention-replay-plan-v1','level':'L0','targets':[],'deployment':origin,
                'case':{'subset':'attention-replay','sample_id':'fixed-prompt'},'position':idx+1,
                'phase':'decode' if idx else 'prefill','prompt_token_ids':prompt,'model_identity':identity,
                'prefix_token_ids':prompt+baseline['token_ids'][:idx],'topology':{'npu':{'tp_size':1,'devices':[device]}}}
        path = folder/'plan.json'
        write(path,plan)
        trace = 'attention-'+uuid4().hex
        invoke(folder,{'operation':'arm','source':lease,'trace_id':trace,'sample_key':'fixed-prompt','native_id':0,
                       'profile':'tensor_alignment','tensor_plan':ref(path)})
        actual, pair = generate(folder/'observed',inputs,payload,trace)
        sealed = invoke(folder,{'operation':'seal','source':lease,'trace_id':trace,'http':pair})
    matched = all(baseline[k] == actual[k] for k in ('prompt_token_ids','token_ids'))
    return {'receipt':sealed['receipt'],'control':control,'tokens_match':matched}


def command(args, request):
    validate(request)
    parent = contract.output_parent(args.work_root,args.run_id)
    if args.plan:
        return 0, {'status':'not_run','operation':'attention-replay','evidence_parent':str(parent)}
    origin, inputs, identity, device = prepare(request)
    contract.check_output(parent,[inputs['model']['root'],request['deployment']['path']])
    folder = parent/uuid4().hex
    folder.mkdir(parents=True)
    summary = {'operation':'attention-replay','attempt':str(folder),'request':request,'deployment':origin}
    try:
        summary.update(capture(folder,request,origin,inputs,identity,device))
        report = folder/'module-report.json'
        comparison = folder/'compare-request.json'
        write(comparison,{'receipt':summary['receipt']})
        cli = contract.release_skill('vllm-precision-compare')/'scripts/compare.py'
        with (folder/'comparison.log').open('w') as log:
            subprocess.run([sys.executable,'-B',str(cli),'--action','attention-replay','--request',str(comparison),
                            '--output',str(report)],stdout=log,stderr=subprocess.STDOUT,check=True)
        result = load(report)
        summary.update(report=ref(report), result=result['result'])
        summary['status'] = 'passed' if summary['tokens_match'] and result['result']=='aligned' else 'failed'
    except TokenSchedulingBlocked as error:
        summary.update(status='blocked', reason=str(error))
    except (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError, TypeError,
            subprocess.SubprocessError) as error:
        summary.update(status='failed', reason=str(error))
    write(folder/'attention-replay-result.json',summary)
    return {'passed':0, 'failed':1, 'blocked':3}[summary['status']],summary
