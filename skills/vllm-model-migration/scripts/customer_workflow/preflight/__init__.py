"""只读检查已提交的观察，保留未发现和字段矛盾的区别。"""
from . import deployment, datasets


class Invalid(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__('；'.join(row['field'] + ' ' + row['basis'] for row in issues))


class Report:
    def __init__(self):
        self.issues = []
        self.pending = []

    def issue(self, field, expected, actual, basis):
        self.issues.append(dict(field='observations.' + field, expected=expected, actual=actual, basis=basis))

    def mapping(self, value, path):
        if isinstance(value, dict):
            return value
        self.issue(path, 'JSON 对象', type(value).__name__, '客户观察契约')
        return {}

    def result(self):
        if self.issues:
            raise Invalid(self.issues)
        return {'status': 'not_run', 'issues': [], 'pending_observations': sorted(set(self.pending))}


def check(task, supplied):
    observed = supplied['observations'] if supplied else {}
    report = Report()
    for field in ('model_resolution', 'image_request', 'target', 'version_review', 'deployment'):
        if field == 'version_review' and isinstance(observed.get('image_request'), dict):
            from migration_contracts.local_image import pinned
            if pinned(observed['image_request']):
                continue
        if field not in observed:
            report.pending.append(field)
    recipe = observed.get('deployment')
    if isinstance(recipe, dict):
        for name in ('dtype', 'model_max_context', 'runtime_model_path', 'sources', 'runtime', 'mounts', 'control_devices',
                     'container_resources', 'registration_check', 'weight_markers', 'max_num_seqs', 'thinking_supported',
                     'capacity_spec', 'runtime_metrics_available'):
            if name not in recipe:
                report.pending.append('deployment.' + name)
    deployment.inspect(task, observed, report)
    datasets.inspect(task, observed, report)
    return report.result()
