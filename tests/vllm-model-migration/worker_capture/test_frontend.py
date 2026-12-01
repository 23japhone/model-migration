"""从正式前端和 generate 实参获取 ID，不推测 cmpl/chatcmpl 后缀。"""
import asyncio
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

VERIFY = next((Path(__file__).resolve().parents[3] / 'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))


class FrontendTests(unittest.TestCase):
    def test_actual_request_and_response_ids(self):
        from verification.runtime.capture.adapters import frontend, engine, state
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, VERIFY_EAGER_ROOT=tmp), patch.object(state, 'ready'):
            root = Path(tmp); folder = root/'request'; folder.mkdir()
            state.write(root/'active.json', {'directory': 'request'})
            state.write(folder/'intent.json', {'session_mode': True, 'trace_id':'trace', 'request_id':'trace'})
            class Inputs:
                @staticmethod
                def assign_request_id(request):
                    request.external_req_id = request.request_id; request.request_id += '-engine-random'
            engine.input_processor(Inputs)
            class Client:
                async def generate(self, prompt, sampling_params, request_id):
                    req = NS(request_id=request_id, prompt_token_ids=[11,22])
                    Inputs.assign_request_id(req)
                    yield NS(request_id=request_id, prompt_token_ids=[11,22], finished=True,
                             outputs=[NS(token_ids=[71,92], finish_reason='length')])
            class Serving:
                def __init__(self): self.engine_client = Client()
                async def create_chat_completion(self, request, raw_request=None):
                    async for _ in self.engine_client.generate('prompt', {}, 'actual-subrequest-X'): pass
                    return NS(id='actual-response-Y')
            frontend.install(Serving, 'create_chat_completion')
            response = asyncio.run(Serving().create_chat_completion(NS(), NS(headers={'X-Precision-Trace':'trace'})))
            self.assertEqual(response.id, 'actual-response-Y')
            self.assertEqual(state.read(folder/'request.json')['internal_id'], 'actual-subrequest-X-engine-random')
            self.assertEqual(state.read(folder/'frontend.json')['response_id'], response.id)
            self.assertEqual(state.read(folder/'engine-output.json')['token_ids'], [71,92])

    def test_audited_target_chat_method_and_source_identity(self):
        from verification.runtime.capture.adapters import frontend, state
        from verification.runtime.capture.adapters.sources import SOURCES
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from worker_capture.fixtures import audited_chat
        digest = '8c41af967ef813bf6fd2e2f16b8eedbbf6098d78c971639a58b6297d1c217c02'
        self.assertIn(digest, SOURCES['vllm.entrypoints.openai.chat_completion.serving'])
        class Sampling: pass
        received = []
        class Client:
            async def generate(self, prompt, sampling_params, request_id, **kwargs):
                received.append((request_id, kwargs))
                for finished in (False, True):
                    yield NS(request_id=request_id, prompt_token_ids=[11,22], finished=finished,
                             outputs=[NS(token_ids=[71,92], finish_reason='length')])
        class Serving(audited_chat.OpenAIServingChat):
            def __init__(self):
                self.engine_client = Client(); self.renderer = NS(tokenizer=object())
                self.reasoning_parser_cls = None
                self.models = NS(model_name=lambda _: 'model')
                self.default_sampling_params = {}
            async def render_chat_request(self, request): return [], ['engine-input']
            async def _get_trace_headers(self, headers): return None
            async def chat_completion_full_generator(self, request, generator, request_id, *args):
                async for _ in generator: pass
                return NS(id=request_id)
            _effective_chat_template_kwargs = lambda self, request: {}
            _base_request_id = lambda self, raw, request_id: request_id
            _maybe_get_adapters = lambda self, request, **kwargs: None
            _get_data_parallel_rank = lambda self, raw: 0
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, VERIFY_EAGER_ROOT=tmp), patch.object(state, 'ready'):
            root=Path(tmp); folder=root/'request'; folder.mkdir()
            state.write(root/'active.json', {'directory':'request'})
            state.write(folder/'intent.json', {'session_mode':True,'trace_id':'trace'})
            with patch.object(audited_chat, 'RequestResponseMetadata', NS, create=True):
                frontend.install(Serving, 'create_chat_completion')
                request=NS(request_id='actual-client-id', max_completion_tokens=2, max_tokens=None,
                           use_beam_search=False, include_reasoning=False, stream=False, priority=3,
                           to_sampling_params=lambda *args: Sampling())
                raw=NS(headers={'X-Precision-Trace':'trace'}, state=NS())
                response=asyncio.run(Serving().create_chat_completion(request, raw_request=raw))
            self.assertEqual(received[0][0], 'chatcmpl-actual-client-id')
            self.assertEqual(received[0][1]['priority'], 3)
            self.assertIs(received[0][1]['reasoning_ended'], True)
            self.assertEqual(state.read(folder/'frontend.json')['response_id'], response.id)
            self.assertEqual(state.read(folder/'engine-output.json')['token_ids'], [71,92])
            self.assertTrue((folder/'frontend-end.json').is_file())

    def test_new_source_uses_observed_contract_and_installs_only_once(self):
        from verification.runtime.capture.adapters import install, state
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, VERIFY_EAGER_ROOT=temp):
            root = Path(temp)
            def load_module(name, source):
                path = root / (name + '.py')
                path.write_text(source)
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                self.enterContext(patch.dict(sys.modules, {name: module}))
                spec.loader.exec_module(module)
                return module

            vendor = load_module('vendor_input', (
                'class Inputs:\n'
                '    @staticmethod\n'
                '    def assign_request_id(incoming, *, suffix):\n'
                '        incoming.external_req_id = incoming.request_id\n'
                '        incoming.request_id += suffix\n'
                '        return incoming\n'))
            module = load_module('vllm.v1.engine.input_processor', 'from vendor_input import Inputs as InputProcessor\n')
            Inputs = vendor.Inputs
            install.attach(module)
            record = state.read(root / ('hook-' + module.__name__ + '.json'))
            self.assertEqual(record['module'], vendor.__name__)
            self.assertEqual(record['sha256'], hashlib.sha256(Path(vendor.__file__).read_bytes()).hexdigest())
            from verification.runtime.capture.adapters.bindings import capabilities as caps
            caps.validate_record(caps.INPUT, record)
            self.assertEqual(record['exported_by'], dict(module=module.__name__,
                             sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()))
            with self.assertRaises(ValueError):
                caps.validate_record(caps.INPUT, {k: v for k, v in record.items() if k != 'exported_by'})
            wrapped = Inputs.assign_request_id
            install.attach(module)
            self.assertIs(Inputs.assign_request_id, wrapped)
            req = NS(request_id='external', prompt_token_ids=[11])
            self.assertIs(wrapped(req, suffix='-private'), req)
            self.assertEqual(req.request_id, 'external-private')
            self.assertTrue((root / ('hook-' + module.__name__ + '.json')).is_file())
            self.assertFalse(list(root.glob('error-*.json')))

    def test_missing_interface_records_reason(self):
        from verification.runtime.capture.adapters import install, state
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, VERIFY_EAGER_ROOT=temp):
            module = NS(__name__='vllm.v1.engine.input_processor', __file__=__file__, InputProcessor=type('Empty', (), {}))
            install.attach(module)
            error, = Path(temp).glob('error-*.json')
            self.assertIn('assign_request_id', state.read(error)['error'])

    def test_relocated_module_and_ambiguous_local_implementations(self):
        from verification.runtime.capture.adapters.bindings import capabilities as caps
        name = 'vllm.vendor.engine.input_processor'
        first = type('InputA', (), {'__module__':name, 'assign_request_id':lambda self,request:request})
        module = NS(__name__=name, InputA=first)
        self.assertEqual(caps.role_for(name, {caps.INPUT}), caps.INPUT)
        self.assertIs(caps.owner(module, caps.INPUT), first)
        moved = 'vllm.vendor.ingress'
        renamed = type('Dispatcher', (), dict(__module__=moved, assign_request_id=lambda self,r:r))
        relocated = NS(__name__=moved, Dispatcher=renamed, imported=first)
        self.assertEqual(list(caps.discover(relocated, {caps.INPUT, caps.CORE})), [caps.INPUT])
        self.assertIs(caps.owner(relocated, caps.INPUT), renamed)
        module.InputB = type('InputB', (), dict(__module__=name, assign_request_id=lambda self,request:request))
        with self.assertRaisesRegex(ValueError, '唯一'):
            caps.owner(module, caps.INPUT)

    def test_renamed_request_and_named_decoy_require_unique_identity(self):
        from verification.runtime.capture.adapters.bindings.arguments import request_after
        def dispatch(request=None, *args, **kwargs):
            pass
        read = request_after(dispatch, 'request_id', 'external_req_id')
        real = NS(request_id='internal-a', external_req_id='a')
        decoy = NS(request_id='internal-b', external_req_id='b')
        self.assertIs(read(None, real, duplicate=real), real)
        with self.assertRaisesRegex(ValueError, '唯一'):
            read(decoy, real)
