"""在真实的模块进入、原地修改及合并返回三个边界验证输入归属。"""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from threading import get_ident
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

VERIFY = next((Path(__file__).resolve().parents[4] / 'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))
from verification.runtime.capture.adapters.alignment import module_boundaries as boundaries


class ModuleBoundaries(unittest.TestCase):
    def test_real_pre_input_and_return_must_share_module_identity(self):
        import torch
        model = torch.nn.Sequential(torch.nn.ReLU(inplace=True))
        name = 'Module.0.ReLU.forward.3'
        seen, errors = [], []
        collector = NS(module_processor=NS(module_stack={get_ident(): [name]}),
                       forward_data_collect=lambda *args: None,
                       forward_input_data_collect=lambda n, m, p, io: seen.append(('in', io.args[0].item())),
                       forward_output_data_collect=lambda n, m, p, io: seen.append(('out', io.output.item())))
        def native_return(module, args, output):
            collector.forward_data_collect(name, module, os.getpid(), NS(args=args, output=output))
        model[0].register_forward_hook(native_return)
        with patch.object(boundaries, 'observer_only', nullcontext):
            with boundaries.module_boundaries(collector, model, errors):
                model(torch.tensor(-4.))
                collector.forward_data_collect(name, model, os.getpid(), NS())
        self.assertEqual(seen, [('in', -4.), ('out', 0.)])
        self.assertEqual(len(errors), 1)
        self.assertIn('前置输入', errors[0]['reason'])
        self.assertFalse(model[0]._forward_pre_hooks)
