"""从同一次普通精度阶段绑定的子集回执建立只读质量投影。"""
from ...contract import check_output, name, object_fields, reference
from ...evidence import begin, bound, finish, write
from ..protocol import ref
from ..run import ERRORS, fail
from .subset import project
from alignment_contract.sample_agreement import subset_name


def validate(request):
    object_fields(request, ('schema_version', 'dataset', 'metrics', 'ordinary_sources'))
    if request['schema_version'] != '1.0' or not isinstance(request['metrics'], list) or not request['metrics']:
        raise ValueError('普通评测投影需要指标数组和版本 1.0')
    name(request['dataset'])
    if not all(isinstance(metric, str) and metric.strip() for metric in request['metrics']):
        raise ValueError('指标名称应为非空文字')
    if not isinstance(request['ordinary_sources'], dict) or not request['ordinary_sources']:
        raise ValueError('缺少普通评测子集回执')
    for subset, source in request['ordinary_sources'].items():
        subset_name(subset)
        reference(source)
    return request


def collected(request, parent):
    results, gaps, protected = {}, [], []
    for subset, source in request['ordinary_sources'].items():
        try:
            protected.append(source['path'])
            original = bound(source)
            protected.extend(original['detailed_report'].get('protected_roots', []))
            data = project(source, request['dataset'], subset, request['metrics'])
            results[subset] = data
            gaps.extend(data['gaps'])
        except (*ERRORS, AttributeError, IndexError) as error:
            gaps.append(subset + '：' + str(error))
    check_output(parent, protected)
    return results, gaps


def shared_fields(values):
    first = values[0]
    return {key:value for key,value in first.items() if all(v.get(key) == value for v in values[1:])}


def batch_references(results):
    refs = {s:r['continuous_batching'] for s,r in results.items() if 'continuous_batching' in r}
    return {'continuous_batching': refs} if refs else {}


def projection(results, gaps, observed):
    shared = shared_fields([row['native']['protocol'] for row in results.values()])
    shared.update(subsets=list(results),
                  sample_identities={s:row['native']['protocol']['sample_identities'][s] for s,row in results.items()},
                  metrics={k:spec for row in results.values() for k,spec in row['native']['protocol']['metrics'].items()})
    values = list(results.values())
    topology = values[0]['topology']
    graph = {s: r['graph_execution'] for s, r in results.items() if 'graph_execution' in r}
    return {**({'graph_execution': graph} if graph else {}), 'format':'task-quality-native-v1', 'hardware':'npu', 'protocol':shared,
            'scores':[score for row in values for score in row['scores']],
            'sample_indexes': {s:row.get('sample_index') for s,row in results.items()},
            'static_conditions':shared_fields([row['static'] for row in values]),
            'topology':topology if all(row['topology'] == topology for row in values) else None,
            'ordinary_sources':observed, 'uncovered':gaps,
            **batch_references(results),
            'available_metrics':{s:row['available_metrics'] for s,row in results.items()}}


def analyze(request, parent, run_id):
    results, gaps = collected(request, parent)
    attempt, manifest = begin(parent, request, run_id, 'quality-analyze')
    manifest['uncovered'] = gaps
    if not results:
        return fail(manifest, ValueError('；'.join(gaps) or '没有可复核的普通结果'), 'blocked')
    observed = {s:request['ordinary_sources'][s] for s in results}
    path = attempt / 'quality-evidence.json'
    write(path, projection(results, gaps, observed))
    manifest['evidence']['quality_evidence'] = ref(path)
    manifest['detailed_report'].update(hardware='npu', formal_requests=0, ordinary_sources=observed,
            native_requests={s:row['native'] for s,row in results.items()}, stable_samples={s:row['stable'] for s,row in results.items()},
            static_by_subset={s:row['static'] for s,row in results.items()})
    manifest['conclusions']['evaluation_validity'] = 'pass'
    return finish(manifest, 'completed')
