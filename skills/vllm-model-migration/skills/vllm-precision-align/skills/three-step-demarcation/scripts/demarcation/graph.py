"""定界只读取真实生成请求的图回执，保留独立的 HTTP 结论。"""
from . import contract  # 初始化可搬迁的总 Skill 路径。
from coordination.runtime import graph_trace


def observed(service, ledger, attempt):
    scope, reason = None, '服务未提供可核验的图部署回执'
    if service.get('deployment'):
        try:
            scope = graph_trace.target(service['deployment'], service['endpoint'])
        except (ValueError, TypeError, KeyError, OSError) as error:
            reason = str(error)

    def lookup(identifier):
        if scope:
            return graph_trace.read(scope, identifier, attempt / 'graph-replays')
        return {'status': 'missing', 'reason': reason}

    return {'scope': scope, **graph_trace.summarize(ledger, lookup)}

def historical(report, service=None):
    if 'graph_execution' not in report:
        return {}
    saved = report['graph_execution']
    scope = saved.get('scope')
    if 'scope' not in saved and service and service.get('deployment'):
        try:
            scope = graph_trace.target(service['deployment'], service['endpoint'])
        except (ValueError, TypeError, KeyError, OSError):
            scope = None
    rows = [graph_trace.recheck(row, scope or {}) for row in saved['requests']]
    return {'graph_execution': {**saved, 'requests': rows, 'counts': graph_trace.count_statuses(rows)}}
