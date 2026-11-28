"""为张量阶段提供与已核对权重和实际二遍预测绑定的 NPU 调用清单。"""
from ..evidence import bound, write
from ..quality.protocol import ref


def optional_inventory(attempt, cases, model_identity, diagnostics):
    for case in cases:
        prediction = bound(case['record'])
        observed = prediction.get('observed_inventory')
        if not observed:
            continue
        try:
            actual = bound(observed)
            for member in actual['rank_evidence']:
                bound(member)
            if not actual['calls']:
                continue
        except (OSError, KeyError, TypeError, ValueError) as error:
            issue = {'subset':case['subset'], 'sample_id':case['sample_id'], 'reason':str(error)}
            diagnostics.setdefault('inventory_issues', []).append(issue)
            continue
        path = attempt / 'npu-tensor-inventory.json'
        write(path, {'format':'tensor-inventory-v1', 'model_identity':model_identity,
                     'hardware':'npu', 'versions':actual['versions'], 'calls':actual['calls'],
                     'uncovered':actual['uncovered'], 'topology':prediction['topology'],
                     'observed_inventory':observed, 'token_sample':case['record']})
        return {'inventory':ref(path)}
    return {}
