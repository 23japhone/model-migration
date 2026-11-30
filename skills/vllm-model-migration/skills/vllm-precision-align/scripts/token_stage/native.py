"""读取首轮有效 NPU 测量的模型协议与失败子集题号名册。"""
from alignment.evidence import bound, safe
from alignment.request import reference
from .selection import case_key

SOURCE_ERRORS = (OSError, ValueError, TypeError, KeyError)


def ordinary_requests(refs):
    declared = refs.get('ordinary_sources', {})
    if not declared:
        return {}
    receipt = bound(refs['verification'])
    if ((receipt.get('task_id'), receipt.get('operation'), receipt.get('status')) !=
            ('verify-agent-plus', 'quality-analyze', 'completed') or
            receipt['detailed_report'].get('ordinary_sources') != declared or
            receipt['evidence'].get('quality_evidence') != refs['measurement']):
        raise ValueError('普通评测的复核回执与首轮来源不符')
    natives = receipt['detailed_report']['native_requests']
    if set(natives) != set(declared):
        raise ValueError('子集复核范围与首轮来源不同')
    return natives


def ordinary_replay(refs, subset, native):
    source = refs['ordinary_sources'][subset]
    original = bound(source)
    if (original.get('task_id'), original.get('operation'), original.get('status')) != (
            'verify-agent-plus', 'run', 'completed'):
        raise ValueError('子集重放缺少已完成的普通评测回执')
    if (native['protocol']['subsets'] != [subset]
            or native['measurement']['deployment'] != original['inputs']['deployment']):
        raise ValueError('子集重放请求与冻结的普通评测输入不同')
    return original


def stable_roster(refs, source, checked):
    details = checked['detailed_report']
    if 'ordinary_sources' in refs:
        ordinary_requests(refs)
        return details['stable_samples']
    if source == refs['receipt']:
        return details.get('stable_samples', {})
    if checked.get('operation') != 'quality-analyze' or checked['inputs']['source'] != refs['receipt']:
        raise ValueError('历史 NPU 复核未绑定原始回执')
    if 'stable_samples' in details:
        return details['stable_samples']
    original = bound(refs['receipt'])
    if (original.get('task_id'), original.get('status'), original['conclusions'].get('evaluation_validity'),
            original['detailed_report'].get('hardware')) != ('verify-agent-plus', 'completed', 'pass', 'npu'):
        raise ValueError('首轮 NPU 名册缺少已验收的原始测量')
    return original['detailed_report'].get('stable_samples', {})


def read_npu(refs, dataset):
    measurement = refs['measurement']
    reference(measurement)
    source = refs.get('verification') or refs['receipt']
    reference(source)
    receipt = bound(source)
    if (receipt.get('task_id') != 'verify-agent-plus' or receipt.get('status') != 'completed'
            or receipt.get('conclusions', {}).get('evaluation_validity') != 'pass'
            or receipt.get('detailed_report', {}).get('hardware') != 'npu'
            or receipt.get('evidence', {}).get('quality_evidence') != measurement):
        raise ValueError('首轮 NPU 成绩与原生有效回执不符')
    projected = bound(measurement)
    if (projected.get('hardware'), projected.get('format'), projected['protocol']['dataset']) != (
            'npu', 'task-quality-native-v1', dataset):
        raise ValueError('首轮 NPU 逐题来源设备、格式或数据集不符')
    return projected, stable_roster(refs, source, receipt)


class NativeScores:
    def __init__(self, report, needed):
        self.npu = {}
        self.stable = {}
        self.ordinary = report.get('evidence', {}).get('ordinary_sources', {})
        self.issues = []
        if not needed:
            return
        refs = report.get('evidence') or {}
        dataset = report['baseline']['dataset']
        if 'measurement' in refs:
            try:
                self.npu, self.stable = read_npu(refs, dataset)
            except SOURCE_ERRORS as error:
                self.issues.append('NPU 原生逐题补取失败：' + safe(error))

    def roster(self, subset):
        if self.ordinary:
            bound(self.ordinary[subset])
        identifiers = self.stable.get(subset, [])
        if not isinstance(identifiers, list):
            raise ValueError('NPU 稳定题号名册格式无效')
        for identifier in identifiers:
            case_key({'subset': subset, 'sample_id': identifier})
        if len(set(identifiers)) != len(identifiers):
            raise ValueError('NPU 子集题号名册重复')
        return identifiers
