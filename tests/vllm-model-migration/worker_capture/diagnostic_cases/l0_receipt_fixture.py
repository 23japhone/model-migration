"""构造用于 L1 选择器与租约测试的同一次容器 L0 回执链。"""
from worker_capture.session_fixture import write


def failed_report(root, diagnostic, target):
    def save(name, doc):
        return write(root/(name + '.json'), doc)
    identity = {'container_id': 'a'*64, 'image_id': 'sha256:' + 'f'*64, 'started_at': 'test'}
    probe = {'executable': '/bin/python3', 'executable_realpath': '/bin/python3'}
    prep = save('prep-l0', {'probe': probe})
    handoff = save('handoff-l0', {'worker_capture': {'receipt': prep}, 'resource': {'kind': 'docker', 'identity': identity}})
    deploy = save('deployment-l0', {'evidence': {'handoff': handoff['path']}, 'detailed_report': {'handoff_sha256': handoff['sha256']}})
    diag = save('incident', {**diagnostic, 'npu_replay': {'native_request': {'measurement': {'deployment': deploy}}}})
    attempt = '1'*64
    inputs = {'level':'L0','targets':[],'diagnostic_request':diag,'attempt_id':attempt}
    scope = {'forward_id':'step','trace_id':'trace','level':'L0','diagnostic_request':diag,'modules':[target]}
    worker = save('worker-l0', scope)
    lease = save('lease-l0', {'plan':save('worker-plan-l0', inputs),'tensor_bundle':worker,'trace_id':'trace',
                              'source':deploy, 'preparation':prep})
    evidence = {'worker_capture':worker, 'source_receipt':lease}
    proof = {'status':'reproduced','capture':worker}
    cap = save('capture-l0', {**scope, **evidence, 'deployment':deploy,'reproduction':proof,'runtime_versions':{'torch':'2.5'}})
    measured = save('measured-l0', {'task_id':'verify-agent-plus','operation':'npu-cpu-capture','status':'completed',
                    'success':True, 'inputs':inputs, 'evidence':{**evidence,'capture':cap}, 'reproduction':proof})
    execution = {'kind':'docker','device':'cpu','torch_version':'2.5','python':probe['executable'],
                 'executable_realpath':probe['executable_realpath'],'identity':identity,'attempt_id':attempt,
                 'capture_receipt':measured,'trace_id':'trace','forward_id':'step'}
    report = save('l0-report', {'task_id':'vllm-precision-compare','operation':'module-cpu','format':'npu-cpu-module-report-v1',
                  'result':'mismatch','diagnostic_request':diag,'capture':cap,'execution':execution,'failed_modules':[target]})
    return diag, report
