"""用已核验的子集名册解析客户声明的原生索引。"""
from alignment_contract.sample_agreement import validate_identity


def verified_indexes(declaration, measured):
    validate_identity(declaration)
    result = {}
    for subset, proof in declaration['subsets'].items():
        recorded = measured.get('sample_indexes', {}).get(subset)
        if not recorded or any(recorded.get(k) != v for k, v in proof.items()):
            continue
        items = recorded['items']
        indexes = {row['native_index']:row['sample_id'] for row in items}
        if len(indexes) == len(items) == len(set(indexes.values())):
            result[subset] = indexes
    return result


def map_samples(baseline, declared, measured, scope):
    identity = baseline.get('sample_identity')
    if identity is None:
        return declared, []
    indexes = verified_indexes(identity, measured)
    candidates = scope if scope is not None else list(identity['subsets'])
    default = candidates[0] if len(candidates) == 1 else None
    mapped, unmatched = [], []
    for row in declared['sample_results']:
        subset = row.get('subset', declared.get('subset') or default)
        identifier = row['sample_id']
        if type(identifier) is int and identifier in indexes.get(subset, {}):
            mapped.append({**row, 'subset':subset, 'sample_id':indexes[subset][identifier],
                           'declared_sample_id':identifier})
        else:
            unmatched.append({'subset':subset, 'sample_id':identifier,
                              'reason':'原生索引缺少唯一子集或一致的数据和选样名册'})
    return {**declared, 'sample_results':mapped}, unmatched
