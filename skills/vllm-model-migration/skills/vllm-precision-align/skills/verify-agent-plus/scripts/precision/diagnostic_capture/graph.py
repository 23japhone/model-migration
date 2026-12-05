"""核对再捕图的部署配置、实际分段顺序与原图预测来源。"""
import re

from ..evidence import bound
from ..inputs import deployment as handoff
from migration_contracts.graph_equivalence import compare as equivalent, same_deployment
from migration_contracts.graph_mode import declared


def comparable(command):
    # 仅监听地址/端口可以变化。编译、融合、权重、TP 和调度参数必须一致。
    values = []
    index = 0
    while index < len(command):
        flag,sep,_ = command[index].partition('=')
        if flag in ('--host','--port'):
            index += 1 if sep else 2
        else:
            values.append(command[index])
            index += 1
    return values


def hashes(values):
    if not values or not all(isinstance(d,str) and re.fullmatch('[0-9a-f]{64}',d) for d in values.values()):
        raise ValueError('重捕图缺少完整的原始文件 SHA256')
    return values


def runtime_files(runtime):
    return runtime['kind'], runtime['python'], runtime['versions'], hashes(runtime['files']), runtime['env']


def image_id(raw,resource):
    if resource['kind']!='docker':
        return None
    image = resource['identity']['image_id']
    declared_id = raw['inputs']['service']['docker'].get('image_id',image)
    if not re.fullmatch('sha256:[0-9a-f]{64}',image) or declared_id!=image:
        raise ValueError('运行镜像的实际内容摘要与已冻结的部署不同')
    return image


def signature(deployment):
    _,raw,data = deployment
    model = data['model']
    files = hashes(model['files'])
    weights = sorted(model['weight_files'])
    if not weights or not set(weights)<=files.keys():
        raise ValueError('重捕图的模型清单缺少权重摘要')
    effective = bound(data['effective_runtime'])['runtime']
    probe = bound(data['worker_capture']['receipt'])['probe']
    versions = probe['graph_versions']
    if not all(versions.get(k) for k in ('torch','torch-npu','vllm','vllm-ascend')):
        raise ValueError('重捕图的实际图后端版本不完整')
    hooks = hashes(probe['graph'])
    if 'vllm_ascend.compilation.acl_graph' not in hooks:
        raise ValueError('缺少实际 ACLGraph 后端源码身份')
    return (files,weights,runtime_files(data['runtime']),runtime_files(effective),data['resource']['kind'],
            image_id(raw,data['resource']),versions,hooks,probe['msprobe_version'],probe['executable_realpath'])


def deployment(native, alternate):
    previous = native['measurement']['deployment']
    deployments = [handoff(ref) for ref in (previous,alternate)]
    commands = [raw['inputs']['service']['command'] for _,raw,_ in deployments]
    if signature(deployments[0])!=signature(deployments[1]):
        raise ValueError('重捕图与原部署的模型、运行时、镜像或图后端来源不同')
    if declared(commands[0]) not in ('FULL','PIECEWISE') or comparable(commands[0]) != comparable(commands[1]):
        raise ValueError('重捕图部署的编译、调度或模型启动命令不同')
    return {**native,'measurement':{**native['measurement'],'deployment':alternate}}


def compare(result, diagnostic, worker):
    scope = diagnostic['npu_replay']
    try:
        original = scope['original_graph_trace']
        current = worker['graph_trace']
        left,right = (bound(s) for s in (original,current))
        original_tokens = bound(diagnostic['predictions']['npu'])['output_token_ids']
        if left['output_ids'] != original_tokens or right['output_ids'][:worker['position']] != original_tokens[:worker['position']]:
            raise ValueError('图执行轨迹的输出与两次接受的 Token 不同')
        frame, = [f for f in right['forwards'] if f['output_index']==worker['position']-1]
        if frame['forward_id']!=worker['forward_id']:
            raise ValueError('采集的目标前向与实际图执行轨迹不同')
        origin = diagnostic['model']['deployment']
        same = same_deployment(origin,scope.get('diagnostic_capture_deployment',origin),bound)
        check = equivalent(left,right,diagnostic['position'],same,bound)
        return {**result,'graph_equivalence':{**check,'original':original,'observed':current}}
    except (OSError,KeyError,IndexError,ValueError,TypeError) as error:
        return {**result,'status':'not_reproduced','reason':str(error)}
