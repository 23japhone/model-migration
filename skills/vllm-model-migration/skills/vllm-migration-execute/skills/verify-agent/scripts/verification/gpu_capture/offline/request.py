"""客户 GPU 收集命令的冻结输入与显式 vLLM 配置。"""
import re


def hex_digest(value):
    return isinstance(value,str) and bool(re.fullmatch('[0-9a-f]{64}',value))


def devices(raw):
    values = raw.split(',')
    if len(set(values)) != len(values) or not all(re.fullmatch('0|[1-9][0-9]*',v) for v in values):
        raise ValueError('--devices 需要按 rank 排序的独立 nvidia-smi 物理 GPU 编号')
    return values


def sampling(config):
    params = dict(config)
    for key in ('retries','retry_interval','timeout'):
        params.pop(key,None)
    params.pop('extra_body',None)
    extra = dict(config.get('extra_body') or {})
    # The frozen input IDs already carry the applied template and its keyword arguments.
    for key in ('chat_template','chat_template_kwargs','return_token_ids'):
        extra.pop(key,None)
    if set(extra).intersection(params):
        raise ValueError('存在重复的 GPU 生成参数来源')
    params.update(extra)
    check_greedy(params)
    if 'stop_seqs' in params:
        if 'stop' in params:
            raise ValueError('停止字符串有多个来源')
        params['stop'] = params.pop('stop_seqs')
    if type(params.get('max_tokens')) is not int or params['max_tokens'] < 1:
        raise ValueError('需要首轮同题已生效的正整数 max_tokens')
    allowed = {'n','temperature','top_p','top_k','min_p','seed','stop','stop_token_ids','max_tokens','min_tokens',
               'ignore_eos','frequency_penalty','presence_penalty','repetition_penalty','logit_bias','bad_words',
               'include_stop_str_in_output','skip_special_tokens','spaces_between_special_tokens','allowed_token_ids'}
    if set(params) - allowed:
        raise ValueError('GPU 无法忠实重放的生成参数：' + ','.join(sorted(set(params)-allowed)))
    return params


def check_greedy(params):
    temp = params.get('temperature')
    if type(temp) not in (float,int) or temp != 0:
        raise ValueError('冻结的 GPU 请求须显式 temperature=0')
    if params.pop('stream',False) is not False or type(params.get('n',1)) is not int or params.get('n',1) != 1:
        raise ValueError('需要单输出非流式请求')


def cases(request):
    if request['format'] == 'tensor-plan-v1':
        return [{**request['case'],'prompt_token_ids':request['prompt_token_ids'],
                 'generation_config':request['protocol']['generation_config']}]
    if request['format'] != 'gpu-token-collection-request-v1' or not hex_digest(request['quality_report_sha256']):
        raise ValueError('无效的 GPU 预测采集请求或质量报告引用')
    items = request['cases']
    if not isinstance(items,list) or not items:
        raise ValueError('GPU 请求缺少冻结的退化题')
    keys = [(row['subset'],row['sample_id']) for row in items]
    if any(not isinstance(k,str) or not k or type(v) not in (str,int) or v == '' for k,v in keys):
        raise ValueError('GPU 采集请求的题号或子集无效')
    if len(keys) != len(set(keys)):
        raise ValueError('GPU 采集请求含重复题目')
    return items



def replay_generation(plan, frozen):
    if frozen.get('quality_report_sha256') != plan['quality_report']['sha256'] or frozen['model_identity'] != plan['model_identity']:
        raise ValueError('GPU 第二遍请求与张量计划不是同一质量报告及模型')
    case = plan['case']
    matches = [row for row in cases(frozen) if all(row[k] == v for k,v in case.items())]
    if len(matches) != 1 or matches[0]['prompt_token_ids'] != plan['prompt_token_ids']:
        raise ValueError('GPU 第二遍未提供该题相同的冻结输入')
    config = matches[0].get('generation_config', frozen.get('generation_config',{}))
    original = plan['protocol']['generation_config']
    for key,value in original.items():
        if key != 'max_tokens' and value is not None and config.get(key) != value:
            raise ValueError('GPU 二三遍显式生成参数冲突：' + key)
    limit = original.get('max_tokens')
    if limit is not None and config['max_tokens'] > limit:
        raise ValueError('GPU 第二遍的生效输出预算超过原协议显式上限')
    return config


def file_backed_loader(name):
    if name not in ('auto','pt','safetensors'):
        raise ValueError('GPU 采集需要受支持的真实文件权重加载方式')
