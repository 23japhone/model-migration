"""提取和互证本次原始生成、Chat 和源响应的异常特征。"""
import re

from .. import contract  # 建立总 Skill 静态资源路径
from ..evidence import bound
from alignment_contract.output_anomaly import analyze, strong_signals

THINK = re.compile(r'\A\s*<(?P<tag>think|reasoning)\b[^>]*>(?P<reasoning>.*?)(?:</(?P=tag)>|\Z)', re.DOTALL)


def raw_evidence(text, request):
    match = THINK.search(text)
    if match is None:
        return analyze(text, request=request)
    return analyze(text[match.end():], match['reasoning'], request=request)


def chat_evidence(choice, request):
    message = choice.get('message') or {}
    return analyze(message.get('content'), message.get('reasoning_content') or message.get('reasoning'),
                   request=request)


def source_evidence(reference, request):
    if reference is None:
        return None
    try:
        response = bound(reference)
        choices = response['choices']
        if len(choices) != 1 or not isinstance(choices[0].get('message'), dict):
            raise ValueError('原始响应缺少可核验的单个 Chat 消息')
        return chat_evidence(choices[0], request)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {'gap': '原始 Chat 响应不可用或摘要不符'}


def classify(raw, chat):
    """返回异常定位及其原因，空结果交由其他协议规则判断。"""
    raw_signals = strong_signals(raw.get('output_anomaly', {}))
    chat_signals = strong_signals(chat.get('output_anomaly', {}))
    source = raw.get('source_output_anomaly')
    if source and source.get('gap'):
        return 'INCONCLUSIVE', source['gap']
    source_signals = strong_signals(source) if source is not None else chat_signals
    if not (raw_signals or chat_signals or source_signals):
        return None, None
    gap = raw.get('comparison_gap')
    if gap:
        return 'INCONCLUSIVE', gap
    if raw_signals & source_signals:
        return 'MODEL_NUMERIC', '可比原始生成复现同一字段的高置信异常，定位到生成侧'
    if not raw_signals and chat_signals & source_signals:
        fields = {channel for channel, _, _ in chat_signals & source_signals}
        if fields.intersection(raw.get('output_anomaly', {}).get('limited_fields', [])):
            return 'INCONCLUSIVE', '原始生成的相关字段未完整检查'
        return 'SERVICE_OUTPUT', '可比原始生成无高置信异常，Chat 侧复现同类异常'
    return 'INCONCLUSIVE', '未在可比重放中复现同一字段和类型的异常'
