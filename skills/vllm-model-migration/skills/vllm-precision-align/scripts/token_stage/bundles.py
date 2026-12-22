"""仅使用与本轮质量来源及选中题目绑定的预测包。"""
from alignment.evidence import bound, safe
from . import gpu_forwards
from alignment.request import fields, reference
from alignment_contract.quality_diagnosis import CONFIRMED_CHANGE
from .transfer import case_refs, transfer_request
from .selection import case_key, degraded

DATA_ERRORS = (OSError, ValueError, TypeError, KeyError)


def package(source, report_sha):
    value = bound(source)
    fields(value, ('format', 'hardware', 'quality_report_sha256', 'cases'), ('source', 'inventory', 'evidence_kind'))
    if value['format'] != 'token-prediction-bundle-v1' or value['quality_report_sha256'] != report_sha:
        raise ValueError('预测包的格式或首轮质量报告摘要不符')
    if value['hardware'] not in ('gpu', 'npu'):
        raise ValueError('预测包缺少有效设备')
    if not isinstance(value['cases'], list):
        raise ValueError('预测包缺少用例数组')
    return value


def check_record(entry, key, bundle, frozen):
    reference(entry['record'])
    value = bound(entry['record'])
    if value.get('sample_id') != key[1] or value.get('subset', key[0]) != key[0]:
        raise ValueError('样本预测内容与预测包的题号或子集不一致')
    if frozen is not None and value.get('prompt_token_ids') != frozen[key]['prompt_token_ids']:
        raise ValueError('GPU 实际输入与冻结请求不同')
    for field in ('raw_logits', 'processed_probs', 'output_token_ids', 'prompt_token_ids'):
        if not isinstance(value.get(field), list):
            raise ValueError('预测记录缺少 ' + field)
    if bundle['hardware'] == 'gpu':
        if 'native_forwards' in value:
            return gpu_forwards.verify(value, entry['record'])
        if frozen is not None or 'graph_mode' in value or 'graph_forwards' in value:
            return None, ['GPU 缺少逐步前向记录，仅比较已提交的预测']
    return None, []


def index_bundles(sources, report_sha, allowed, issued_request=None):
    indexed = {}
    owners = {}
    uncovered = []
    for source in sources:
        try:
            bundle = package(source, report_sha)
            issued = issued_request() if issued_request and 'source' in bundle else None
            frozen = transfer_request(bundle, source, issued)
        except DATA_ERRORS as error:
            uncovered.append({'source': source, 'reason': safe(error)})
            continue
        for case in bundle['cases']:
            try:
                key = case_key(case)
                if key not in allowed:
                    continue
                address = (bundle['hardware'], key)
                if address in indexed:
                    indexed[address] = None
                    raise ValueError('同侧同题有多个预测，不能确定实际请求')
                fields(case, ('subset', 'sample_id', 'record'), ('review', 'cpu'))
                case = case_refs(case, source, frozen is not None)
                trace, gaps = check_record(case, key, bundle, frozen)
                if trace is not None:
                    if trace in owners:
                        indexed[owners[trace]] = None
                        raise ValueError('多道题重复绑定同一 GPU trace_id，不能确认预测归属')
                    owners[trace] = address
                indexed[address] = {**case, 'bundle': source}
                if gaps:
                    indexed[address]['capture_gaps'] = gaps
            except DATA_ERRORS as error:
                identity = {k:case[k] for k in ('subset','sample_id') if isinstance(case,dict) and k in case}
                uncovered.append({'source': source, **identity, 'reason': safe(error)})
    return indexed, uncovered


def review_scores(entry, device, report_sha):
    source = entry.get('review')
    if not source:
        raise ValueError(device + ' 缺少第二遍同轮逐题评分')
    reference(source)
    value = bound(source)
    if (case_key(value) != case_key(entry) or value.get('hardware') != device
            or value.get('record_sha256') != entry['record']['sha256']
            or value.get('quality_report_sha256') != report_sha):
        raise ValueError(device + ' 评分与本次预测的身份不符')
    if value.get('status') == 'unavailable':
        raise ValueError(device + ' 同轮逐题评分不可用：' + str(value.get('reason', '缺少评分')))
    if not isinstance(value.get('metrics'), dict):
        raise ValueError('第二遍同轮逐题评分缺少指标')
    return value['metrics']


def reproduce(case, entries, report_sha):
    try:
        gpu, npu = [review_scores(entries[side], side, report_sha) for side in ('gpu', 'npu')]
    except DATA_ERRORS as error:
        return [{'metric': trigger['metric'], 'status': 'not_evaluated', 'reason': safe(error)}
                for trigger in case['triggers']]
    results = []
    for trigger in case['triggers']:
        metric = trigger['metric']
        row = {'metric': metric, 'first_round_subset': trigger['subset']}
        try:
            status = reproduction_status(trigger, gpu[metric], npu[metric])
            row.update(status=status, gpu_score=gpu[metric], npu_score=npu[metric])
            if 'change' in trigger:
                row['change'] = trigger['change']
        except DATA_ERRORS as error:
            row.update(status='not_evaluated', reason=safe(error))
        results.append(row)
    return results


def reproduction_status(trigger, gpu, npu):
    worse = degraded(gpu, npu, trigger['direction'])
    basis = trigger['selection_basis']
    if basis == CONFIRMED_CHANGE:
        lowered = trigger['change'] in ('degraded', 'correct_to_wrong')
        return 'reproduced' if gpu != npu and worse == lowered else 'not_reproduced'
    if basis == 'regressed_sample':
        return 'reproduced' if worse else 'not_reproduced'
    return 'degradation_observed' if worse else 'no_degradation_observed'
