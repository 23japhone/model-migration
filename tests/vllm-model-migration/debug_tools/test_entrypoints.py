"""安装来源、载体执行和公开 GPU 采集的离线边界。"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch
import zipfile

VERIFY = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent'
sys.path[:0] = [str(VERIFY / 'scripts'), str(VERIFY.parents[3] / 'scripts')]
import gpu_collect
from verification.debug_tools import deployment, transport
from verification.debug_tools.environment import artifacts, worker
from verification.gpu_capture.offline import driver
from migration_contracts.debug_tool_install import validate


class Entrypoints(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()

    def test_docker_target_and_readonly_wheel_mount(self):
        source = self.folder / 'wheels'
        opts = {'wheelhouse': str(source)}
        req = {'runtime': {'kind':'docker','python':'/venv/bin/python','env':{}},
               'service':{'ownership':'owned'}, 'debug_tool_install':opts}
        args, dest = deployment.wheel_mount(req, 'owner')
        self.assertFalse(args)
        source.mkdir()
        (source/'SHA256SUMS').touch()
        self.assertEqual(deployment.wheel_mount(req, 'owner'), (['--mount',
                         f'type=bind,src={source},dst={dest},readonly'], dest))
        resource = {'kind':'docker','ownership':'owned','identity':{'container_id':'container'},
                    'debug_wheelhouse':dest}
        manifest = {'detailed_report':{'runtime_checks':{'executable_realpath':'/real/python'}}}
        def probe(prefix, argv, log, **kwargs):
            self.assertEqual(prefix[:5], ['docker','exec','-i','container','/venv/bin/python'])
            options = json.loads(kwargs['input_text'])
            self.assertEqual(options['spec']['wheelhouse'], dest)
            return 'DEBUG_TOOL_JSON={"status":"reused"}'
        with patch.object(transport.execution, 'execute', side_effect=probe) as run:
            deployment.prepare(req, resource, self.folder, manifest)
        self.assertEqual(run.call_count, 2)
        ref = manifest['detailed_report']['debug_tools']['receipt']
        self.assertTrue(Path(ref['path']).is_file())
        self.assertEqual(len(ref['sha256']), 64)

    def test_native_selection_and_fixed_build(self):
        capture = {'adapter':'msprobe_pytorch_aclgraph'}
        self.assertTrue(deployment.npu_plan({'worker_capture':capture})['native'])
        self.assertFalse(deployment.npu_plan({'worker_capture':dict(capture, native_dump=False)})['native'])
        def build(argv, **kwargs):
            if 'build.py' in argv:
                self.assertEqual(argv[0], sys.executable)
                self.assertIn('include-mod=aclgraph_dump', argv)
                target = kwargs['cwd'] / 'artifacts'
                target.mkdir(parents=True)
                with zipfile.ZipFile(target/'mindstudio_probe-26.0.0-py3-none-any.whl','w') as pkg:
                    pkg.writestr('msprobe/lib/aclgraph_dump_ext.test.so','fixture')
        with patch.object(artifacts.subprocess, 'run', side_effect=build) as run:
            path, origin = artifacts.acquire(self.folder, {'native':True}, artifacts.PROBE,'26.0.0')
        self.assertTrue(path.is_file())
        self.assertIn(artifacts.REVISION, origin)
        self.assertIn(artifacts.REVISION, run.call_args_list[1].args[0])
        with self.assertRaisesRegex(ValueError,'版本'):
            artifacts.acquire(self.folder, {'native':True}, artifacts.PROBE,'99')

    def test_online_sources_failure_and_python_floor(self):
        document = {'urls':[{'filename':'mindstudio_probe-26.0.0-py3-none-any.whl', 'yanked':False,
                             'url':'https://files.pythonhosted.org/probe.whl','digests':{'sha256':'0'*64}}]}
        with patch.object(artifacts,'urlopen',side_effect=[BytesIO(json.dumps(document).encode()),BytesIO(b'wrong')]), \
             self.assertRaisesRegex(ValueError,'SHA256'):
            artifacts.acquire(self.folder, {}, artifacts.PROBE,'26.0.0')
        with patch.object(artifacts,'urlopen',side_effect=OSError('offline')), self.assertRaisesRegex(OSError,'offline'):
            artifacts.acquire(self.folder, {}, artifacts.MINDIE,'0.1.4')
        with patch.object(worker.sys,'version_info',(3,10)), patch.object(worker.util,'find_spec',return_value=None), \
             self.assertRaisesRegex(ValueError,'3.11'):
            worker.install_missing({}, artifacts.MINDIE, {}, '0.1.4')

    def test_gpu_cli_checks_tensor_before_engine_and_skips_tokens(self):
        model = self.folder / 'model'
        model.mkdir()
        for tensor in (True,False):
            output = self.folder / ('tensor' if tensor else 'token')
            path = self.folder / 'request.json'
            row = {'subset':'subset','sample_id':1,'prompt_token_ids':[1]}
            base = {'model_identity':'a'*64,'model_files':{'config.json':'b'*64}}
            if tensor:
                req = dict(base, format='tensor-plan-v1', case=row, prompt_token_ids=[1],
                           protocol={'generation_config':{}},runtime_versions={'gpu':{'msprobe':'1.2.3'}})
            else:
                req = dict(base, format='gpu-token-collection-request-v1',cases=[row],quality_report_sha256='a'*64)
            path.write_text(json.dumps(req))
            with self.subTest(tensor=tensor), ExitStack() as stack:
                args = ['gpu_collect.py','--request',str(path),'--model',str(model),'--devices','0',
                        '--output',str(output),'--debug-wheelhouse',str(self.folder)]
                stack.enter_context(patch.object(sys,'argv',args))
                stack.enter_context(patch.dict(os.environ))
                stack.enter_context(patch.object(sys,'path',list(sys.path)))
                stack.enter_context(patch.object(driver,'validate'))
                stack.enter_context(patch.object(driver,'validate_topology'))
                stack.enter_context(patch.object(driver,'uuid_mapping',return_value=['GPU-test']))
                install = stack.enter_context(patch.object(transport,'local_run',return_value={
                    'packages':{'mindstudio-probe':{'status':'failed','reason':'missing wheel'}}}))
                engine = stack.enter_context(patch.object(driver,'engine',side_effect=RuntimeError('test engine')))
                stack.enter_context(redirect_stdout(StringIO()))
                error = stack.enter_context(redirect_stderr(StringIO()))
                self.assertEqual(gpu_collect.main(), 1)
                self.assertEqual(install.call_count, int(tensor))
                self.assertEqual(engine.call_count, int(not tensor))
                if tensor:
                    self.assertEqual(install.call_args.args[1]['packages'], {'mindstudio-probe':'1.2.3'})
                    self.assertIn('missing wheel', error.getvalue())

    def test_wheelhouse_contract(self):
        validate({'wheelhouse':str(self.folder)})
        for options in [{}, {'wheelhouse':'../wheels'}, {'wheelhouse':'/'}, {'wheelhouse':'/w','index':'x'}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate(options)
