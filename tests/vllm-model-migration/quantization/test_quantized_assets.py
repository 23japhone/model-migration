"""量化资产解析与实际 loader 选择的回归。"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .fixture import ROOT, put
from verification.runtime.capture.adapters.quantization import inventory, resolver
from migration_contracts.quantization import declaration, from_files

sys.path.insert(0, str(ROOT/'skills/vllm-migration-prepare/skills/vllm-model-prepare/scripts'))
from model_prepare.weights import validate_weights
from model_prepare.quantized_weights import check_blocks, metadata


class AssetTests(unittest.TestCase):
    def test_modelslim_shards_and_changed_description(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = put(root/'quant_model_description.json', {'a.weight':'W8A8'})
            names = ['quant_model_description.json']
            for i in (1, 2):
                name = f'quant_model_weights-{i:05}-of-00002.safetensors'
                header = json.dumps({f'{i}.weight':{'dtype':'I8','shape':[1],'data_offsets':[0,1]}}).encode()
                (root/name).write_bytes(struct.pack('<Q',len(header))+header+b'0')
                names.append(name)
            weights = validate_weights(root, names)
            self.assertEqual(weights['files'], names[1:])
            info = metadata(root, {}, weights, [{'path':names[0],'sha256':source['sha256']}])
            self.assertEqual(info['quantization']['layers'], {'a':'W8A8'})
            with self.assertRaisesRegex(ValueError, '分片'):
                validate_weights(root, names[:-1])
            put(root/names[0], {'a.weight':'W4A8'})
            with self.assertRaisesRegex(ValueError, '资产身份'):
                from_files({}, root, {names[0]:source['sha256']})

    def test_block_scales_match_padded_weight_shape(self):
        tensors = {'a.weight':{'dtype':'F8_E4M3','shape':[129,256]},
                   'a.weight_scale_inv':{'dtype':'F32','shape':[2,2]}}
        check_blocks(tensors, [128,128])
        for bad in ({'dtype':'F32','shape':[1,2]}, {'dtype':'F16','shape':[2,2]}):
            with self.subTest(scale=bad), self.assertRaisesRegex(ValueError, '逆缩放'):
                check_blocks({**tensors, 'a.weight_scale_inv':bad}, [128,128])
        with self.assertRaisesRegex(ValueError, 'FP8 权重'):
            check_blocks({}, [128,128])

    def test_loader_choices_scopes_and_actual_storage(self):
        class Layer:
            def named_parameters(self, recurse):
                return [('weight', SimpleNamespace(dtype='torch.int8'))]
            def named_buffers(self, recurse):
                return []
        class Method:
            def apply(self, layer, value):
                return value
        class Config:
            def get_quant_method(self, layer, prefix):
                return Method()
            def get_name(self):
                return 'test'
        text, vision, root_config = Layer(), Layer(), SimpleNamespace(vision_config=object())
        vision.config = root_config.vision_config
        config = Config()
        runner = SimpleNamespace(vllm_config=SimpleNamespace(quant_config=config),
            model_config=SimpleNamespace(hf_config=root_config, dtype='torch.float16'),
            get_model=lambda:SimpleNamespace(named_modules=lambda:[('text',text),('vision',vision)]))
        before = Config.get_quant_method
        with resolver.selections(runner) as selected:
            for name, layer in runner.get_model().named_modules():
                layer.quant_method = config.get_quant_method(layer, name)
        self.assertIs(Config.get_quant_method, before)
        info = declaration({'vision_config':{'quantization_config':{'quant_method':'test'}}})
        observed, methods = inventory.inspect(runner, info, selected)
        self.assertEqual(set(methods), {'vision'})
        self.assertEqual(observed['layers']['vision']['selected_prefix'], 'vision')
        vision.quant_method = Method()
        self.assertFalse(inventory.inspect(runner, info, selected)[1])
