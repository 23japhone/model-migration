"""核验 msProbe 原生 CSV 汇总与同一 API 的逐前向输出。"""
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re

from .inputs import checked_ref

MEASURES = {'余弦相似度', '最大绝对误差', '双百指标', '双千指标', '双万指标', '二进制一致错误率',
            '误差均衡性', '均方根误差', '小值域错误占比', '相对误差最大值', '相对误差平均值',
            'inf/nan错误率', '相对误差错误率', '绝对误差错误率', 'ULP误差最大值', 'ULP误差平均值',
            'ULP误差大于阈值占比', 'Max Absolute Error', 'Cosine Similarity', 'Error Rate'}


def read_rows(ref, required):
    with checked_ref(ref).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError('acc_check 原生 CSV 表头无效')
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError('acc_check CSV 行列数无效')
    return rows


def number(value):
    try:
        Decimal(value)
        return True
    except (InvalidOperation, TypeError):
        return False


def skip_status(message):
    lower = message.lower()
    cpu = (r"(?:not (?:implemented|supported)|unsupported) (?:by |on |for |in )?(?:the )?['\"]?cpu\b"
           r"|\bcpu(?: backend| implementation)? (?:is )?(?:unsupported|not (?:supported|implemented))"
           r"|with arguments from the ['\"]cpu['\"] backend")
    if re.search(cpu, lower):
        return 'unsupported_cpu'
    if 'not support for acc_check' in lower or 'black list or not in white list' in lower:
        return 'unsupported_api'
    if any(token in lower for token in ('out of memory', 'runtimeerror', 'acl error', 'device error',
                                        'size mismatch', 'expected scalar type', 'invalid argument', 'could not run')):
        return 'runtime_error'
    return 'skipped' if message else 'unknown'


def detail_status(row):
    status = (row['Status'] or '').strip().lower()
    message = row.get('Message') or ''
    if status == 'skip':
        return skip_status(message)
    if status in ('pass', 'warning'):
        return status
    if status != 'error':
        return 'unknown'
    if any(number(row.get(key)) for key in MEASURES):
        return 'numeric_error'
    return 'comparison_error'


def agrees(value, statuses):
    if value in ('pass', 'true'):
        # Native aggregate may skip None outputs and still record a pass.
        return not statuses.intersection({'numeric_error', 'comparison_error', 'warning'})
    if value == 'false':
        return bool(statuses.intersection({'numeric_error', 'comparison_error', 'warning'}))
    if value == 'error':
        return bool(statuses.intersection({'numeric_error', 'comparison_error'}))
    if value == 'warning':
        return 'warning' in statuses
    if value == 'skip':
        return not statuses.intersection({'pass', 'warning', 'numeric_error', 'comparison_error'})
    return False


def assess(summary, details, expected):
    if len(summary) != 1:
        return {'status': 'missing_evidence', 'reason': '前向汇总缺失或重复', 'outputs': []}
    native = (summary[0]['Forward Test Success'] or '').strip().lower()
    indexes = [index for index, _ in details]
    if len(set(indexes)) != len(indexes) or any(i >= max(expected, 1) for i in indexes):
        return {'status': 'missing_evidence', 'reason': '前向输出序号重复或越界', 'outputs': []}
    outputs = [{'index': i, 'status': detail_status(row), 'native': row} for i, row in sorted(details)]
    statuses = {item['status'] for item in outputs}
    missing = sorted(set(range(expected)) - set(indexes))
    result = {'summary': summary[0], 'outputs': outputs, 'missing_outputs': missing}
    if not outputs or not agrees(native, statuses):
        return {**result, 'status': 'missing_evidence', 'reason': '前向汇总与逐输出证据缺失或矛盾'}
    for status in ('numeric_error', 'comparison_error', 'unsupported_cpu', 'unsupported_api', 'runtime_error',
                   'unknown', 'skipped', 'warning'):
        if status in statuses:
            return {**result, 'status': status}
    return {**result, 'status': 'missing_evidence' if missing or not expected else 'pass'}


def evaluate(result_ref, details_ref, expected):
    summaries = defaultdict(list)
    for row in read_rows(result_ref, {'API name', 'Forward Test Success'}):
        name = (row['API name'] or '') + '.forward'
        if name not in expected:
            raise ValueError('acc_check 汇总包含本次未执行的 API')
        summaries[name].append(row)
    details = defaultdict(list)
    for row in read_rows(details_ref, {'API Name', 'Status', 'Message'}):
        match = re.fullmatch(r'(.+)\.(forward|backward)\.output\.(0|[1-9][0-9]*)', row['API Name'] or '')
        if not match or match[1] + '.forward' not in expected:
            raise ValueError('acc_check 明细调用与执行清单不符')
        if match[2] == 'forward':
            details[match[1] + '.forward'].append((int(match[3]), row))
    return {name: assess(summaries[name], details[name], count) for name, count in expected.items()}
