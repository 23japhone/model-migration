"""重读某个普通评测子集的原生统计、原题身份与同轮重放配置。"""
from decimal import Decimal
from pathlib import Path

from ...evidence import bound
from ...history import reanalyze
from ...inputs import canonical, dataset
from ...runtime.evalscope.metrics import check_coverage, check_semantics, raw_unit
from ..history import original_config, source_run
from ..native import quality_reviews
from ..protocol import SCORING_KEYS, prompt_config, sample_index, stable_ids
from ..projection import read_score, sample_score, subset_metric
from ..runtime import ordinary as static_conditions


def metric(report, task, name):
    selector = task['metrics'].get(name, {}).get('selector')
    names = {'accuracy', 'acc'} if name in ('accuracy', 'acc') else {name}
    if selector and selector['name'] in names:
        matches = [m for m in report['metrics'] if m.get('identity') == selector]
    else:
        matches = [m for m in report['metrics'] if m['identity']['name'] in names]
    if len(matches) != 1:
        raise ValueError('未唯一匹配原生指标 ' + name)
    selected = matches[0]
    check_coverage(selected, task)
    return selected


def sample_kind(selector, semantics, unit, direction):
    semantic_id = semantics.get('semantic_id')
    concept = semantic_id.split('.')[-2] if isinstance(semantic_id, str) and '.' in semantic_id else selector['name']
    binary = (concept.casefold() in ('accuracy', 'acc', 'exact_match') and selector['aggregation'] == 'mean'
              and direction == 'higher' and unit in ('ratio', 'percent'))
    return 'binary' if binary else 'numeric'


def spec_for(metric, reviews):
    selector = metric['identity']
    unit, _ = raw_unit(metric['semantics'])
    direction = {'higher_is_better': 'higher', 'lower_is_better': 'lower'}[metric['semantics']['direction']]
    if metric['semantics']['kind'] != 'quality' or not unit:
        raise ValueError('缺少原生质量指标的方向或单位')
    native = selector['name']
    keys = {k for _, values in reviews for k in values}
    aliases = {'accuracy', 'acc'} if native in ('acc', 'accuracy') else {native}
    matched = aliases & keys
    # 未能唯一定位原生逐题字段时，保留可验证的总分，并标出逐题缺口。
    sample_key = next(iter(matched)) if len(matched) == 1 else native
    kind = sample_kind(selector, metric['semantics'], unit, direction)
    return {'selector': selector, 'unit': unit, 'direction': direction,
            'sample_metric': sample_key, 'sample_kind': kind}, len(matched) == 1


def read_reviews(task, identifiers):
    file = Path(task['output_root']) / 'evalscope/reviews' / task['model_abbr']
    file /= task['benchmark'] + '_' + task['subset'] + '.jsonl'
    identities = dict(zip(task['sample_ids'], identifiers, strict=True)) if identifiers else {}
    return [(identities.get(r['id']), r['sample_score']['score']['value']) for r in quality_reviews(file)]


def native_score(raw, task, reviews, name):
    subset = task['subset']
    selected = metric(raw, task, name)
    spec, paired = spec_for(selected, reviews)
    data = {**spec, 'metric':name, 'subset':subset}
    count = selected['num']
    if paired and all(identifier is not None for identifier, _ in reviews):
        row = read_score(raw, {subset:reviews}, data)
    else:
        value = subset_metric(selected, subset, count).get('score')
        row = {**data, 'value':check_semantics({**selected, 'score':value}, spec) if value is not None else None,
               'aggregation':spec['selector']['aggregation'], 'samples':[]}
    row.update(count=count, selector=spec['selector'])
    if selected['semantics'].get('value_range'):
        row['value_range'] = selected['semantics']['value_range']
    if paired and spec['selector']['aggregation'] == 'mean':
        try:
            total = sum(Decimal(str(sample_score(values, spec))) for _, values in reviews)
            if float(total / count) == row['value']:
                row['native_sum'] = str(total)
        except ValueError:
            pass  # 可缺逐题字段；普通报告仍提供原生分数与分母。

    row['native_total'] = check_semantics(selected, spec) if selected.get('score') is not None else None
    row['sample_mean_verified'] = 'native_sum' in row
    return spec, row, bool(row['samples'])


def native_scores(raw, task, identifiers, names):
    reviews = read_reviews(task, identifiers)
    scores, specs, gaps = [], {}, []
    for name in names:
        try:
            spec, row, paired = native_score(raw, task, reviews, name)
            if row.get('error'):
                gaps.append(f"{task['subset']}/{name} 子集分缺失：{row['error']}")
            if not paired:
                gaps.append(f"{task['subset']}/{name} 缺少唯一的逐题身份或原生评分字段")
            scores.append(row)
            specs[name] = spec
        except (KeyError, TypeError, ValueError) as error:
            gaps.append(f"{task['subset']}/{name}：{error}")
    return scores, specs, gaps


def replay(original, task, asset, specs):
    details = original['detailed_report']
    conditions = details['conditions']
    cfg = original_config(original, details['files'])
    benchmark, subset = task['benchmark'], task['subset']
    args = cfg['dataset_args'][benchmark]
    data = original['inputs']['dataset']
    revision = asset.get('revision') or asset['identity']['sha256']
    version = conditions['evaluator_version']
    proto = {'dataset': benchmark, 'evaluator': 'evalscope', 'evaluator_version': version,
             'subsets': [subset], 'split': args['eval_split'], 'task_name': benchmark, 'dataset_revision': revision,
             'task_revision': conditions['datasets'][0].get('evaluation_version') or version,
             'model_identity': canonical(conditions['model_files']), 'dataset_identity': asset['identity']['sha256'],
             'sample_identities': {subset: asset['selection']['sha256']}, 'generation_config': cfg['generation_config'],
             'prompt_config': prompt_config(cfg, args, cfg['generation_config']),
             'scoring_config': {'judge': cfg['judge'], **{k: args[k] for k in SCORING_KEYS if k in args}},
             'metrics': specs}
    measurement = {k:v for k,v in original['inputs'].items() if k != 'targets'}
    # 固定原始运行保存的配置；客户任务续接时临时请求路径可能已更换。
    archived = next(k for k in details['files'] if Path(k).parent == Path(original['report_path']).parent
                    and Path(k).stem == 'source-config')
    measurement['evaluator'] = {**measurement['evaluator'], 'config': {'path': archived, 'sha256': details['files'][archived]}}
    return {'schema_version':'1.0', 'measurement':measurement, 'protocol':proto, 'datasets':{subset:data},
            'scores':[{'subset':subset, 'metric':key, **spec} for key,spec in specs.items()]}


def project(source, benchmark, subset, names):
    original = source_run({'source': source})
    details = original['detailed_report']
    task, = details['tasks']
    expected = ('run', 'pass', 'evalscope', benchmark, subset)
    if task.get('capture_required') is not True:
        raise ValueError('普通结果缺少冻结样本和 HTTP 身份证据')
    if (original['operation'], details.get('context_validation'), task.get('backend'), task['benchmark'], task['subset']) != expected:
        raise ValueError('需要当前数据集、子集对应的普通 EvalScope NPU 测量')
    result, = reanalyze(original)
    if not result['valid']:
        raise ValueError('普通评测原生回执复核失败：' + '；'.join(result['errors']))
    asset = dataset(original['inputs']['dataset'])
    conditions = details['conditions']
    if (conditions['selection'], conditions['dataset']) != (asset['selection']['sha256'], asset['identity']):
        raise ValueError('普通评测样本选择与原始数据不同')
    identity_gaps = []
    try:
        identifiers = stable_ids(asset)
    except (ValueError, KeyError, IndexError, TypeError) as error:
        identifiers = []
        identity_gaps.append(f'{subset} 逐题身份无法核对：{error}')
    scores, specs, gaps = native_scores(result['native_details'], task, identifiers, names)
    if bound(source) != original:
        raise ValueError('普通精度回执在复核期间发生变化')
    native = replay(original, task, asset, specs)
    p = native['protocol']
    # 每个普通子集有独立数据回执。跨科总分要求可核对的同一模型、评测规则及运行条件。
    common = {k: p[k] for k in ('dataset','model_identity','evaluator_version','task_revision','split',
                                  'generation_config','prompt_config','scoring_config')}
    data_request = bound(original['inputs']['dataset']).get('inputs', {})
    origin = {k:data_request[k] for k in ('source','recipe','url','path','revision') if k in data_request}
    identity = canonical({**common, 'dataset_source': origin, 'deployment': original['inputs']['deployment'],
                          'server_generation': conditions['server_generation'],
                          'adapter_sources': conditions['evaluator_identity']['configuration_sources']})
    for score in scores:
        score['aggregation_identity'] = identity
    inventory = [row['identity'] for row in result['native_details']['metrics']]
    graph = {'graph_execution': result['graph_execution']} if 'graph_execution' in result else {}
    if 'continuous_batching' in result:
        graph['continuous_batching'] = result['continuous_batching']
    return {**graph, 'scores': scores, 'native': native, 'available_metrics': inventory, 'gaps': gaps + identity_gaps,
            'sample_index':sample_index(p, task, identifiers),
            'stable': identifiers, 'static': static_conditions(conditions), 'topology': details.get('topology')}
