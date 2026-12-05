"""把原生 EvalScope 的单题成绩绑定到此次 HTTP 与引擎请求。"""
import math

from ..offline.request import sampling


def messages(items):
    return [(row['role'], row['content']) for row in items]


def verify_transcript(http, pred, review, scheduler):
    req, response = http['request'], http['response']
    if (http['status'], http['path']) != (200, '/v1/chat/completions'):
        raise ValueError('评分来源缺少成功的非流式 Chat HTTP 请求')
    native = pred['model_output']
    if not response['id'] or (native['id'], scheduler['external_id']) != (response['id'], response['id']):
        raise ValueError('HTTP、引擎调度与原生预测缺少相同的请求 ID')
    if native['model'] != response['model'] or req['model'] != response['model']:
        raise ValueError('评分模型与 HTTP 请求或响应不同')
    choice, = response['choices']
    predicted, = native['choices']
    if choice['finish_reason'] not in ('length', 'stop'):
        raise ValueError('GPU 原生评分请求异常结束')
    transcript = messages(req['messages']) + [('assistant', choice['message']['content'])]
    if (predicted['message']['content'] != choice['message']['content'] or
            messages(pred['messages']) != transcript or messages(review['messages']) != transcript):
        raise ValueError('HTTP 问答与原生预测或评审的消息历史不同')
    return req, response['usage']


def verify_request(req, usage, scheduler, options):
    if scheduler['prompt_ids'] != options['prompt_token_ids'] or usage['prompt_tokens'] != len(scheduler['prompt_ids']):
        raise ValueError('原始 HTTP 请求的实际 prompt 与指定样本不同')
    # 提示模板已由实际 prompt ID 核对，EvalScope 客户端重试等传输设置由 sampling 去除。
    envelope = {'model', 'messages', 'n', 'stream', 'chat_template', 'chat_template_kwargs', 'return_token_ids'}
    actual = {k:v for k,v in req.items() if k not in envelope and v is not None}
    expected = {k:v for k,v in sampling(options['generation_config']).items() if k != 'n' and v is not None}
    if actual != expected:
        raise ValueError('HTTP 解码参数与指定样本不同')
    if req.get('stream', False) or req.get('n', 1) != 1:
        raise ValueError('GPU 只支持单一非流式原生回答')


def native_score(pred, review, report, subset, metric, index):
    scored = review['sample_score']
    if (pred['index'], review['index'], scored['sample_id']) != (index, index, index) or scored['score']['status'] != 'success':
        raise ValueError('原生预测与成功评审的样本编号不同')
    summary = report['execution_summary']
    if tuple(summary[k] for k in ('requested', 'succeeded', 'errored', 'incomplete')) != (1, 1, 0, False):
        raise ValueError('普通质量评测须成功完成唯一请求')
    row, = (r for r in report['metrics'] if r['identity']['name'] == metric)
    group, = (s for category in row['categories'] for s in category['subsets'] if s['name'] == subset)
    value = scored['score']['value'][metric]
    if type(value) not in (int, float) or not math.isfinite(value) or row['score'] != value or group['score'] != value:
        raise ValueError('原生总分、子集分、逐题成绩不同')
    return value


def verify_score(http, pred, review, report, scheduler, options, *, subset, metric, index):
    req, usage = verify_transcript(http, pred, review, scheduler)
    verify_request(req, usage, scheduler, options)
    return native_score(pred, review, report, subset, metric, index), usage['completion_tokens']
