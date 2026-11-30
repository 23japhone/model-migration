"""以原有容差调用公开 Token 比较入口，核对同一 NPU 在两次前向的实际预测。"""
from pathlib import Path
import shutil
import subprocess
import sys

from ..contract import release_skill
from ..evidence import bound, verify_files, write
from ..quality.protocol import ref


def target(folder, label, case, prefix, prediction, original=None):
    row = {**case,'prompt_token_ids':prefix,'output_token_ids':[prediction['token_id']],
           'evidence_kind':'runtime','stop_reason':'length'}
    for field in ('raw_logits','processed_probs'):
        source = prediction[field]
        if isinstance(source,list):
            row[field] = [source]
            continue
        path = Path(source['path'])
        if original:
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('二遍预测向量应位于样本目录内')
            path = Path(original['path']).parent / path
        verify_files({str(path):source['sha256']})
        dest = folder/f'{label}-{field}.bin'
        shutil.copyfile(path,dest)
        verify_files({str(dest):source['sha256']})
        row[field] = [{**source,'path':dest.name}]
    path = folder/f'{label}.json'
    write(path,row)
    return ref(path)


def compare(folder, diagnostic, capture):
    original = diagnostic['predictions']['npu']
    row = bound(original)
    index = diagnostic['position'] - 1
    pred = {k:row[k][index] for k in ('raw_logits','processed_probs')}
    pred['token_id'] = row['output_token_ids'][index]
    case, prefix = diagnostic['case'], diagnostic['prefix_token_ids']
    left = target(folder,'original-npu',case,prefix,pred,original)
    right = target(folder,'replayed-npu',case,prefix,capture['prediction'])
    request = {'case':case, 'token_alignment':diagnostic['token_alignment'], 'gpu':left,'npu':right}
    path, output = folder/'prediction-check-request.json',folder/'prediction-check-report.json'
    write(path, request)
    cli = release_skill('vllm-precision-compare')/'scripts/compare.py'
    with (folder/'prediction-check.stderr').open('w') as log:
        subprocess.run([sys.executable,'-B',str(cli),'--action','token','--request',str(path),'--output',str(output)],
                       check=True, stdout=subprocess.DEVNULL,stderr=log,timeout=600)
    reference = ref(output)
    report = bound(reference)
    if report['evidence']['request'] != ref(path) or report.get('validity') != 'valid':
        raise ValueError('复现比较缺少当前预测的有效回执')
    statuses = {'aligned':'reproduced','mismatch':'not_reproduced'}
    return {'status':statuses[report['result']],'original':original,'position':index+1,'comparison':reference}
