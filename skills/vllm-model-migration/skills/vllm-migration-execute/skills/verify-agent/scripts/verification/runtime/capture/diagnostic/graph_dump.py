"""将已绑定调用的真实输入投影为 msProbe acc_check 的离线复测输入。"""
import os
from pathlib import Path
import shutil

from ....evidence import write_json
from ..tensors import file_ref


def argument(node, folder, files):
    if not isinstance(node,dict):
        return {'type':type(node).__name__,'value':node}
    if node['kind'] in ('tuple','list'):
        return [argument(v,folder,files) for v in node['items']]
    if node['kind'] == 'torch_dtype' and node['value'] in ('torch.int8','torch.bfloat16'):
        return {'type':'torch.dtype','value':node['value']}
    if node['kind']!='tensor':
        raise ValueError('acc_check 不支持此原始参数类型')
    name = Path(node['path']).name
    if name not in files:
        path = folder/name
        try:
            os.link(node['path'], path)
        except OSError:
            shutil.copyfile(node['path'],path)
        files[name] = file_ref(path, folder)
    if files[name]['sha256'] != node['sha256']:
        raise ValueError('独立复测输入与图张量摘要不一致')
    return {'type':'torch.Tensor','dtype':'torch.'+node['dtype'],'shape':node['shape'],'datapath':name}


def package(row, directory):
    data,files = {},{}
    tensors = directory/'dump_tensor_data'
    tensors.mkdir(parents=True)
    for i,api in enumerate(row['graph_apis']):
        parts = api['operator'].split('.')
        if len(parts)<2 or parts[0] not in ('aten','npu') or 'uncovered' in api:
            continue
        ns,op = parts[:2]
        symbol = 'Aten.'+'.'.join(parts[1:]) if ns=='aten' else 'NPU.'+op
        name = symbol+'.'+str(i)+'.forward'
        node = api['output']
        outputs = node['items'] if isinstance(node,dict) and node.get('kind') in ('tuple','list') else [node]
        data[name] = {'input_args':[argument(v,tensors,files) for v in api['args']['items']],
                      'input_kwargs':{k:argument(v,tensors,files) for k,v in api['kwargs']['items'].items()},
                      'output':[argument(v,tensors,files) for v in outputs]}
        api['isolated_name'] = name
    if not data:
        return {}
    path = directory/'dump.json'
    write_json(path,{'task':'tensor','framework':'pytorch','level':'L1','dump_data_dir':'dump_tensor_data','data':data})
    return {'dump_json':file_ref(path,directory),'dump_files':list(files.values()),'api_names':list(data)}
