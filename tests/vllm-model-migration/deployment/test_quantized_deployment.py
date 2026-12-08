"""量化声明、实际部署路由及回执消费的离线回归。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path.insert(0, str(ROOT / 'scripts'))
from migration_contracts.quantization import declaration, launch_options


class DeclarationTests(unittest.TestCase):
    def test_nested_and_explicit_auto(self):
        info = declaration({'text_config': {'quantization_config': {'quant_method': 'custom'}}})
        self.assertEqual(info['method'], 'custom')
        self.assertEqual(info['sources'], ['config.json:text_config.quantization_config'])
        self.assertEqual(launch_options(info, {}), {})
        with self.assertRaises(ValueError):
            launch_options(info, {'quantization': 'different'})

    def test_wrong_method_or_malformed_is_not_unquantized(self):
        with self.assertRaises(ValueError):
            declaration({'quantization_config': {}})
        with self.assertRaises(ValueError):
            declaration({'text_config': {'quantization_config': {'quant_method': 'a'}},
                         'quantization_config': {'quant_method': 'b'}})

    def test_modelslim_overrides_and_float(self):
        info = declaration({}, {'model.linear.weight': 'W8A8', 'model.skip.weight': 'FLOAT'})
        self.assertEqual(info['method'], 'ascend')
        self.assertEqual(info['layers']['model.skip'], 'FLOAT')
        self.assertEqual(launch_options(info, {}), {'quantization':'ascend'})
        self.assertIsNone(declaration({}, {'model.skip.weight':'FLOAT'}))
