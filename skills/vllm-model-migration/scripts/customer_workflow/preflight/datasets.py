"""评分任务只接受可评分的已选 split。"""
import csv
from itertools import islice
from pathlib import Path

from ..evaluation import routing


def inspect(task, observed, report):
    for dataset in task['accuracy']['datasets']:
        name = dataset['name']
        try:
            catalog = routing.catalog(task, dataset, observed)
        except (KeyError, TypeError, ValueError):
            report.pending.append('datasets.' + name)
            continue
        prefix = ('datasets_by_evaluator.' + dataset['evaluator'] if 'datasets_by_evaluator' in observed else 'datasets')
        field = prefix + '.' + name
        catalog = report.mapping(catalog, field)
        preparation = report.mapping(catalog.get('preparation', {}), field + '.preparation')
        rows = catalog.get('subsets', [])
        if not isinstance(rows, list):
            report.issue(field + '.subsets', '子集列表', type(rows).__name__, '原生数据集目录')
            continue
        source_path = preparation.get('path')
        if isinstance(source_path, str) and Path(source_path).resolve() != Path(dataset['path']).resolve():
            report.issue(field + '.preparation.path', dataset['path'], source_path, '客户指定的数据目录')
        selected_splits(dataset, rows, preparation, field, report)


def selected_splits(dataset, rows, preparation, field, report):
    for i, value in enumerate(rows):
        base = field + '.subsets[' + str(i) + ']'
        row = report.mapping(value, base)
        selected = dataset['subset_list']
        if selected != -1 and row.get('name') not in selected:
            continue
        if preparation.get('recipe') == 'ceval' and row.get('split') == 'test' and not labeled_test(dataset, row):
            report.issue(base + '.split', '带公开答案的 split，例如 val', 'test', 'C-Eval 官方 test 不提供评分答案')

def labeled_test(dataset, row):
    name = row.get('source_file')
    if not isinstance(name, str) or not name:
        return False
    root = Path(dataset['path'])
    path = root / name
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_file():
        return False
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream)
        if 'answer' not in (rows.fieldnames or ()):
            return False
        count = 0
        for record in islice(rows, dataset['limit']):
            if record.get('answer') not in ('A', 'B', 'C', 'D'):
                return False
            count += 1
    return count > 0
