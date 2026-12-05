"""独立核查原始 GDN 实参仅将本请求已解析的物理行从跨重放身份中移出。"""
import hashlib
import json


def verify(row,payload):
    proof = row['state_row_binding']
    operator = row['reference_hint']['operator']
    index = {'ascend.gdn_conv':4,'ascend.gdn_recurrent':8,'ascend.gdn_chunk':8}[operator]
    items = payload['args']['items']
    slot = items[index]
    if (proof['operator']!=operator or proof['argument']!=index or slot['kind']!='tensor' or slot['shape']!=[1]
            or slot['dtype'] not in ('int32','int64') or proof['capacity']!=items[index+1]
            or not 0<=proof['physical_row']<proof['capacity']):
        raise ValueError('GDN 实际物理行或容量与绑定不同')
    import torch
    from ..l0_data import argument_tensor
    if int(argument_tensor(row['args']['items'][index],torch).item())!=proof['physical_row']:
        raise ValueError('GDN 行绑定与原始设备实参值不同')
    items[index] = 'resolved_request_state_row:'+slot['dtype']
    data = json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    if hashlib.sha256(data).hexdigest()!=row['input_sha256']:
        raise ValueError('GDN 逻辑输入或已解析状态的摘要不同')
