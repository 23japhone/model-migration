"""Combine observed W8A8 results with the independent msProbe outcome."""
from ..l0_data import DATA_ERRORS


def validate_peers(capture, module, l0):
    from migration_contracts.w8a8_tp import key, peer_targets
    allowed = {key(row) for row in peer_targets(capture['targets'],module,l0)}
    for row in capture['modules']:
        peers = row.get('w8a8_collective_peers', [])
        observed = {key(peer) for peer in peers}
        if (len(observed) != len(peers) or not observed <= allowed
                or any(member[:2] != key(row)[:2] for member in observed)):
            raise ValueError('L1 通信同伴重复或未绑定已核验的 L0 输入')


def compare(row, capture, diagnostic, get_context, folder, native_replay):
    from ..container.w8a8 import observed
    native = {'basis':'isolated_acc_check', 'status':'unavailable',
              'reason':row.get('isolated_unavailable', '没有可绑定的原生 API 实物'),
              'uncovered':row.get('native_gaps', [])}
    if row.get('api_names'):
        try:
            apis, csv = native_replay(row, capture, get_context, folder)
            native = {'basis':'isolated_acc_check', 'status':'completed' if csv else 'incomplete',
                      'apis':apis, 'csv':csv, 'uncovered':row.get('native_gaps', [])}
        except DATA_ERRORS as error:
            native['reason'] = str(error)
    try:
        apis, execution = observed(row, capture, diagnostic, folder)
    except DATA_ERRORS as error:
        apis, execution = [{'api':'W8A8', 'kind':'npu_api', 'status':'missing_evidence', 'reason':str(error)}], None
    return apis, native, execution
