"""Derive L1 communication evidence scope from a sealed W8A8 L0 failure."""

TARGET = ('module_path','occurrence','rank','input_sha256')


def key(row):
    return tuple(row[name] for name in TARGET)


def communication_targets(targets, report, capture):
    failed = {key(row) for row in report['modules'] if row.get('result') == 'fail'
              and {'collective','module_output'}.intersection(row.get('failure_boundaries', ()))}
    requested = {key(target) for target in targets} & failed
    return {(row['module_path'],row['occurrence']) for row in capture['modules'] if key(row) in requested
            and 'w8a8' in row and has_collective(row['w8a8'].get('tp', {}))}


def has_collective(tp):
    return tp.get('gather_output') or tp.get('kind') == 'row' and tp.get('reduce_results')


def peer_targets(targets, report, capture):
    selected = communication_targets(targets, report, capture)
    peers = [{name:row[name] for name in TARGET} for row in capture['modules']
             if (row['module_path'],row['occurrence']) in selected and row.get('w8a8')]
    peers.sort(key=key)
    return peers
