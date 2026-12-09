"""只读普通评测回执，按客户 GPU 声明生成交集报告。"""
from alignment.evidence import bound, ref, safe, write
from alignment.request import fields, name, reference
from alignment_contract.sample_agreement import subset_name


def validate(request):
    fields(request, ('schema_version','baseline','ordinary_sources'), ('uncovered',))
    baseline = request['baseline']
    if request['schema_version'] != '1.0' or not isinstance(baseline.get('scores'), list) or not baseline['scores']:
        raise ValueError('缺少待比较的客户评分项')
    name(baseline['dataset'])
    for row in baseline['scores']:
        if not isinstance(row.get('metric'), str) or not row['metric'].strip():
            raise ValueError('客户评分项缺少指标名称')
    if not isinstance(request['ordinary_sources'], dict) or not request['ordinary_sources']:
        raise ValueError('缺少本次普通评测结果')
    for subset, source in request['ordinary_sources'].items():
        subset_name(subset)
        reference(source)
    if not isinstance(request.get('uncovered', []), list) or not all(isinstance(s, str) for s in request.get('uncovered', [])):
        raise ValueError('缺项说明必须为字符串数组')
    return request


def compare(request, children):
    baseline = request['baseline']
    native = {'schema_version':'1.0', 'dataset':baseline['dataset'], 'ordinary_sources':request['ordinary_sources'],
              'metrics':list(dict.fromkeys(r['metric'] for r in baseline['scores']))}
    try:
        verification, measurement = children.native('quality-analyze', native, 'ordinary')
    except (ValueError, KeyError, TypeError) as error:
        missing = [*request.get('uncovered', []), safe(error)]
        report = children.attempt / 'quality-report.json'
        write(report, {'baseline':baseline, 'quality_measurement_started':False, 'formal_requests':0,
                       'conclusions':{'evaluation_validity':'not_evaluated', 'comparability':'not_evaluated',
                                      'precision_target':'not_evaluated'}, 'missing':missing})
        return {'quality_report':ref(report), 'alignment_status':'not_evaluated', 'uncovered':missing}

    sources = bound(measurement)['ordinary_sources']
    measured = {'verification':verification, 'measurement':measurement, 'ordinary_sources':sources, 'source':'reused'}
    if len(sources) == 1:
        measured['receipt'] = next(iter(sources.values()))
    report = children.compare(baseline, measured, None, uncovered=request.get('uncovered', []))
    return {**measured, 'quality_report':report, 'alignment_status':bound(report)['conclusions']['precision_target']}
