"""CPU-only unittest, run in the existing isolated NNsight environment."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import accelerate.hooks as hooks
import accelerate.utils.modeling as modeling
from attribution_policy import pin_offload_weights, materialization_policy


class PolicyTests(unittest.TestCase):
    def test_aliases_and_tied_map_survive(self):
        model = torch.nn.Module(); model.a = torch.nn.Linear(3, 3, bias=False); model.b = torch.nn.Linear(3, 3, bias=False)
        value = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        tied = {value.data_ptr(): {0: 'qualified-shared-device-value'}}
        for module in (model.a, model.b):
            module._hf_hook = SimpleNamespace(offload=True, offload_buffers=False, place_submodules=False,
                                             weights_map={'weight': value}, tied_params_map=tied)
        report = pin_offload_weights(model, pin=lambda t: t.clone())
        a, b = model.a._hf_hook.weights_map['weight'], model.b._hf_hook.weights_map['weight']
        self.assertIs(a, b); self.assertTrue(torch.equal(a, value)); self.assertEqual(report['unique_tensors'], 1)
        self.assertIs(tied[a.data_ptr()], tied[value.data_ptr()])

    def test_noncontiguous_is_refused(self):
        model = torch.nn.Linear(3, 3, bias=False)
        model._hf_hook = SimpleNamespace(offload=True, offload_buffers=False, place_submodules=False,
            weights_map={'weight': torch.arange(9).reshape(3, 3).T}, tied_params_map=None)
        with self.assertRaisesRegex(ValueError, 'contiguous'): pin_offload_weights(model, pin=lambda t: t.clone())

    def test_policy_is_uniform_and_restored_after_exception(self):
        old_to, old_clear = torch.Tensor.to, modeling.clear_device_cache
        calls = []
        def fake_set(*args, **kwargs): calls.append(kwargs['clear_cache'])
        with patch.object(hooks, 'set_module_tensor_to_device', fake_set):
            for option in (False, True):
                with self.assertRaisesRegex(RuntimeError, 'injected'):
                    with materialization_policy(clear_cache=option, observe=True):
                        hooks.set_module_tensor_to_device(torch.nn.Linear(1, 1), 'weight', 'cpu')
                        raise RuntimeError('injected')
                self.assertIs(hooks.set_module_tensor_to_device, fake_set)
                self.assertIs(torch.Tensor.to, old_to); self.assertIs(modeling.clear_device_cache, old_clear)
        self.assertEqual(calls, [False, True])


if __name__ == '__main__': unittest.main(verbosity=2)
