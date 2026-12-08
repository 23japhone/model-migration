"""独立采集可以跨容差重算，共享的现场、来源及 dtype 策略均须一致。"""
from ..evidence import bound


def capture_identity(diagnostic):
    policy = diagnostic['tensor_tolerances']
    identity = dict(diagnostic)
    identity.pop('prediction_evidence_kind', None)
    identity['tensor_tolerances'] = {k: v for k, v in policy.items() if k != 'floating_overrides'}
    return identity


def check_capture(diagnostic_ref, capture_dict, level):
    current = bound(diagnostic_ref).value
    original = bound(capture_dict['diagnostic_request']).value
    if (current.get('format') != 'npu-cpu-diagnostic-request-v1'
            or capture_dict.get('format') != 'npu-cpu-capture-v1' or capture_dict.get('level') != level
            or capture_identity(current) != capture_identity(original)):
        raise ValueError('采集与诊断请求的来源、现场或层级不一致')
    if capture_dict.get('w8a8_mode') != current.get('model', {}).get('w8a8_mode'):
        raise ValueError('W8A8 采集与冻结配方不一致')
    return current
