"""以真实重放输出判定图路径，再单列独立 acc_check 的结果和原始 CSV。"""
from ..l0_data import DATA_ERRORS, argument_tensor, check_inputs, convert
from ..l0_slots import slots
from .replay import api


TOKEN_MAJOR = {'aten.mm.default','aten.linear.default','aten.addmm.default','vllm.unquantized_gemm.default',
               'vllm.all_reduce.default','vllm.maybe_chunk_residual.default','npu.npu_add_rms_norm.default','npu.npu_rms_norm.default',
               '_C_ascend.npu_add_rms_norm_bias.default','_C_ascend.npu_gemma_rms_norm.default'}


def token_rows(name,args,count,start=0):
    if name not in TOKEN_MAJOR or not args:
        return None
    input_ = args[1 if name=='aten.addmm.default' else 0]
    if getattr(input_,'ndim',0)>=2 and count < input_.shape[0]:
        if start + count > input_.shape[0]:
            raise ValueError('成员有效区间超过物理张量')
        return input_.shape[0],count,start
    return None


def checked(entry,count,thresholds,start=0):
    import torch
    def materialize(node):
        return argument_tensor(node,torch)
    args,kwargs = (convert(entry[k],materialize) for k in ('args','kwargs'))
    with torch.inference_mode():
        if entry['operator']=='vllm.all_reduce.default':
            if not entry.get('peer_inputs'):
                raise ValueError('本次 all_reduce 缺少完整 TP 组输入')
            values = [materialize(n) for n in entry['peer_inputs']]
            if any(v.shape!=values[0].shape or v.dtype!=values[0].dtype for v in values):
                raise ValueError('all_reduce 输入的 shape 或 dtype 不同')
            expected = torch.stack([v.double() for v in values]).sum(dim=0).to(values[0].dtype)
        else:
            expected = api(entry['operator'],args,kwargs,count,torch)
        rows = slots(entry['output'],expected,['output'],thresholds,torch,token_rows(entry['operator'],args,count,start))
    states = {r['result'] for r in rows}
    status = 'numeric_error' if 'fail' in states else 'missing_evidence' if 'not_evaluated' in states else 'pass'
    return {'status':status,'slots':rows}


BACKENDS = {'ascend.attention_backend':'AscendAttentionBackendImpl attention forward',
            'ascend.kv_write':'DeviceOperator.reshape_and_cache',
            'ascend.gdn_conv':'torch.ops._C_ascend.npu_causal_conv1d_custom',
            'ascend.gdn_recurrent':'torch.ops._C_ascend.npu_recurrent_gated_delta_rule',
            'ascend.gdn_chunk':'chunk_gated_delta_rule and SSM writeback'}


def evaluate(row,thresholds):
    reports = []
    for item in row['graph_apis']:
        meta = {'api':BACKENDS.get(item['operator'],item['operator']),'reference_op':item['operator'],'execution':item['execution'],'basis':'graph_execution_vs_cpu',
                'kind':'backend_boundary' if item['operator'].startswith('ascend.') else 'dispatched_api'}
        if row.get('state_backend') == 'eager':
            meta['basis'] = 'eager_backend_vs_cpu'
        if 'uncovered' in item:
            reports.append({**meta,'status':'unsupported_cpu','reason':item['uncovered']})
            continue
        if 'physical_input_sha256' in row and item['operator']==row['reference_hint']['operator']:
            try:
                check_inputs({**row,'args':item['args'],'kwargs':item['kwargs']})
            except DATA_ERRORS as exc:
                reports.append({**meta,'status':'missing_evidence','reason':str(exc)})
                continue
        try:
            reports.append({**meta,**checked(item,row['valid_tokens'],thresholds,row.get('token_range', [0])[0])})
        except (ImportError,*DATA_ERRORS) as exc:
            reports.append({**meta,'status':'unsupported_cpu','reason':str(exc)})
    return reports
