"""Focused CUDA-hidden CPU controls for public-request pressure helpers."""
from dataclasses import replace
import asyncio
import gc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pressure


class PlanningTests(unittest.TestCase):
    def memory(self, allocated=18472220672, free=28900000000):
        return dict(allocated=allocated, free=free, host_available_bytes=64*pressure.GIB)

    def calibration(self, highwater=1635910144):
        return dict(phase_highwater_bytes=highwater, known_logits_floor_bytes=912384,
                    warm_first_peak_bytes=1635910144, warm_resume_peak_bytes=118906368,
                    warm_first_resident_bytes=pressure.KV_BYTES, safety_margin_bytes=pressure.SAFETY_BYTES)

    def test_same_public_generation_arithmetic_not_batch_copy_demand(self):
        memory = self.memory()
        plan = pressure.plan_pressure(pressure.PressureConfig(), memory, self.calibration(), 4 * pressure.KV_BYTES)
        self.assertEqual(plan["required_bytes"], 1635910144)
        self.assertEqual(plan["threshold_bytes"], 4320264704)
        self.assertEqual(plan["target_free_bytes"], 4186046976)
        self.assertNotEqual(plan["required_bytes"], 8 * pressure.KV_BYTES)
        self.assertLessEqual(max(plan["before_live_bound"], plan["after_peak_screen_bytes"]), 41 * pressure.GIB)
        pressure.require_pressure_target(pressure.PressureConfig(), plan,
            dict(free=plan["expected_free_bytes"], allocated=plan["before_live_bound"]))

    def test_old_full_projection_highwater_is_retained(self):
        plan = pressure.plan_pressure(pressure.PressureConfig(), self.memory(),
                                      self.calibration(8011317760), 4 * pressure.KV_BYTES)
        self.assertEqual(plan["required_bytes"], 8011317760)
        self.assertEqual(plan["target_free_bytes"], 10561454592)

    def test_ceiling_and_policy_fail_closed(self):
        with self.assertRaisesRegex(pressure.PressureRefused, "41 GiB cap"):
            pressure.plan_pressure(pressure.PressureConfig(), self.memory(20*pressure.GIB, 30*pressure.GIB),
                                   self.calibration(), 4*pressure.KV_BYTES)
        for patch_values in ({"safety_margin_bytes": 0}, {"phase_highwater_bytes": 805306368},
                             {"warm_first_peak_bytes": None}, {"known_logits_floor_bytes": 0}):
            with self.subTest(patch_values=patch_values), self.assertRaises(pressure.PressureRefused):
                pressure.plan_pressure(pressure.PressureConfig(), self.memory(1, 40*pressure.GIB),
                                       dict(self.calibration(), **patch_values), 4*pressure.KV_BYTES)

    def test_pressure_target_miss_is_failure_not_retuning(self):
        config = pressure.PressureConfig()
        plan = pressure.plan_pressure(config, self.memory(), self.calibration(), 4*pressure.KV_BYTES)
        with self.assertRaisesRegex(pressure.PressureRefused, "without retuning"):
            pressure.require_pressure_target(config, plan, dict(free=plan["threshold_bytes"]+1, allocated=1))

    def test_rounded_host_budget_not_logical_payload(self):
        config = pressure.PressureConfig()
        self.assertEqual(pressure.HOST_RESERVED_PER_IMAGE, 939524096)
        memory = self.memory()
        memory['host_available_bytes'] = config.min_host_available_bytes + 4*pressure.KV_BYTES
        with self.assertRaisesRegex(pressure.PressureRefused, 'rounded blocker host storage'):
            pressure.plan_pressure(config, memory, self.calibration(), 4*pressure.KV_BYTES)
        memory['host_available_bytes'] = config.min_host_available_bytes + 4*pressure.HOST_RESERVED_PER_IMAGE
        plan = pressure.plan_pressure(config, memory, self.calibration(), 4*pressure.KV_BYTES)
        self.assertEqual(plan['host_park_reserved_bound_bytes'], int(3.5*pressure.GIB))

    def test_four_images_must_have_disjoint_actual_ranges(self):
        self.assertEqual(pressure.disjoint_ranges_bytes([dict(address=100, bytes=20), dict(address=120, bytes=20)]), 40)
        with self.assertRaisesRegex(pressure.PressureRefused, "share/overlap"):
            pressure.disjoint_ranges_bytes([dict(address=100, bytes=20), dict(address=110, bytes=20)])

    def test_prospectively_fixed_configuration(self):
        for change in ({"blocker_count": 3}, {"max_live_device_bytes": 40*pressure.GIB},
                       {"target_shortfall_bytes": 1}, {"ballast_chunk_bytes": 123}, {"blocker_count": True}):
            with self.subTest(change=change), self.assertRaises(pressure.PressureRefused):
                replace(pressure.PressureConfig(), **change).validate()


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(prompt_ids=list(range(8192)), tool_ids=list(range(8)))

    def test_refused_and_after_park_request_keep_same_session_and_input(self):
        first = pressure.generation_request(self.case, "target")
        second = pressure.generation_request(self.case, "target")
        self.assertEqual(first, second)
        self.assertEqual(first["hints"]["generation_projection"], pressure.MODE)
        self.assertFalse(first["hints"]["stop_on_eos"])

    def test_continuation_uses_received_pending_suffix(self):
        previous = dict(metrics=dict(generation=dict(generated_ids=[101, 202], pending_suffix=[202],
                              cached_generated_tokens=1, stop_reason="max_new_tokens")))
        result = pressure.generation_request(self.case, "target", previous=previous)
        self.assertEqual(result["sent_ids"], [202] + self.case["tool_ids"])
        self.assertEqual(result["full_prompt_ids"], self.case["prompt_ids"] + [101, 202] + self.case["tool_ids"])
        self.assertEqual(result["id"], "target")

    def test_error_or_early_stop_cannot_supply_continuation(self):
        for previous in ({}, {"generation": {"generated_ids": [1], "pending_suffix": [1], "cached_generated_tokens": 0}},
                         {"generation": {"generated_ids": [1,2], "pending_suffix": [2], "cached_generated_tokens": 1, "stop_reason": "eos"}}):
            with self.assertRaises(pressure.PressureRefused):
                pressure.generation_request(self.case, "target", previous=previous)


class ObserverTests(unittest.TestCase):
    def test_import_and_constructor_do_not_import_torch_or_create_output(self):
        script = (f"import runpy,sys,tempfile,pathlib; m=runpy.run_path({str(Path(pressure.__file__))!r}); "
                  "g=m['PressureGate']('/not-created-r9w'); "
                  "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules; "
                  "assert not pathlib.Path('/not-created-r9w').exists(); assert not g.observe()['executions']")
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_actual_observer_copies_inputs_and_retains_only_weak_model(self):
        import torch
        from djinn.server import generation_workspace
        class Model:
            config = SimpleNamespace(_commit_hash="selected-revision")
        model = Model()
        reference = weakref.ref(model)
        inputs = dict(input_ids=torch.tensor([[1,2,3]]), _generation_params=dict(use_generate=True, max_new_tokens=2))
        with tempfile.TemporaryDirectory(prefix="r9w-pressure-cpu-") as out:
            gate = pressure.PressureGate(out)
            with patch.object(generation_workspace, "generation_workspace_floor", return_value=912384):
                token = gate.execution_begin(None, model, inputs, (), dict(session_id="warm", execution_phase=pressure.PHASE))
            gate.execution_end(token, result=({"generation_projection": {"mode": pressure.MODE}},
                SimpleNamespace(memory_peak_mb=12, success=True, duration_ms=1.0)))
            inputs['input_ids'][0,0] = 99
            inputs['_generation_params']['max_new_tokens'] = 9
            row = gate.observe()['executions'][0]
            self.assertEqual(row['request']['input_ids'], [[1,2,3]])
            self.assertEqual(row['request']['generation_params']['max_new_tokens'], 2)
            self.assertEqual(row['memory_peak_bytes'], 12*pressure.MIB)
            del model
            gc.collect()
            self.assertIsNone(reference())
            self.assertFalse(torch.cuda.is_initialized())

    def test_failure_record_does_not_claim_success_or_hold_error_object(self):
        with tempfile.TemporaryDirectory(prefix="r9w-pressure-cpu-") as out:
            gate = pressure.PressureGate(out)
            token = gate.execution_begin(None, object(), {}, (), dict(session_id="target"))
            gate.execution_end(token, error=RuntimeError("actual forward failed"))
            row = gate.observe()['executions'][0]
            self.assertFalse(row['completed'])
            self.assertIn('actual forward failed', row['error'])
            with self.assertRaises(pressure.PressureRefused):
                gate.execution_end(token, error=RuntimeError('duplicate'))
            self.assertFalse(gate.handles({'op':'stop'}))
            self.assertTrue(gate.handles({'op':'pressure_release'}))


class CalibrationTests(unittest.TestCase):
    """CPU metadata fixture, not a replacement for real GPU KV observations."""
    def setUp(self):
        import torch
        from djinn.server.gpu_reservation import GpuReservationController
        self.torch = torch
        self.temporary = tempfile.TemporaryDirectory(prefix='r9w-pressure-calibration-')
        self.addCleanup(self.temporary.cleanup)
        self.gate = pressure.PressureGate(self.temporary.name)
        self.blockers = [f'blocker{i}' for i in range(4)]
        self.gate.bind(object(), SimpleNamespace(_sessions=dict.fromkeys(self.blockers)))
        self.command = dict(op='pressure_prepare', warm_session_id='warm',
                            blocker_ids=self.blockers, target_id='target')
        class Model:
            config = SimpleNamespace(_commit_hash='selected')
        self.model = Model()
        params = dict(max_new_tokens=2, do_sample=False, stop_on_eos=False,
                      generation_projection=pressure.MODE)
        from djinn.server import generation_workspace
        with patch.object(generation_workspace, 'generation_workspace_floor', return_value=912384):
            for sid, length in [('warm',8192), ('warm',9)] + [(sid,8192) for sid in self.blockers]:
                token = self.gate.execution_begin(None, self.model,
                    dict(input_ids=torch.arange(length)[None], _generation_params=params,
                         past_key_values=object() if length == 9 else None), (),
                    dict(session_id=sid, execution_phase=pressure.PHASE))
                projection = dict(mode=pressure.MODE, first_full_reason=None, head_calls=2,
                                  final_projection_calls=1, full_projection_calls=1,
                                  input_positions=length+1, projected_positions=2)
                peak = 1635910144 if length == 8192 else 118906368
                self.gate.execution_end(token, result=({'generation_projection':projection},
                    SimpleNamespace(memory_peak_mb=peak/pressure.MIB, duration_ms=1.0, success=True)))
        placement, address = {}, 100000000
        for sid in self.blockers:
            ranges = []
            for _ in range(56):
                ranges.append(dict(address=address, bytes=pressure.KV_BYTES//56,
                                   storage_bytes=pressure.KV_BYTES//56, shape=[1,4,8193,128],
                                   dtype='torch.float16', device='cuda:0', contiguous=True))
                address += pressure.KV_BYTES//56
            placement[sid] = dict(kv_resident=True, is_swapped=False, cache_len=8193,
                                  device_bytes=pressure.KV_BYTES, ranges=ranges)
        self.placement = placement
        self.controller = GpuReservationController(safety_margin_bytes=pressure.SAFETY_BYTES)
        self.controller.observe_workspace(pressure.PHASE, 1635910144)

    def calibrate(self):
        from djinn.server import generation_workspace
        with patch.object(self.gate, '_placement', return_value=self.placement), \
             patch.object(self.gate, '_snapshot', return_value=PlanningTests().memory()), \
             patch.object(generation_workspace, 'generation_workspace_floor', return_value=912384), \
             patch.object(self.torch.cuda, 'synchronize'), patch.object(self.torch.cuda, 'empty_cache') as flush:
            result = self.gate._calibrate(self.command, self.torch, self.controller)
            self.assertEqual(flush.call_count, 1)
        return result

    def test_real_server_params_without_routing_hint_calibrate_once(self):
        self.assertNotIn('use_generate', self.gate.report['executions'][0]['request']['generation_params'])
        plan = self.calibrate()
        self.assertEqual(plan['required_bytes'], 1635910144)
        self.assertEqual(plan['blocker_release_bytes'], 4*pressure.KV_BYTES)
        self.assertEqual(plan['calibration']['warm_indices'], [0,1])
        self.assertEqual(self.controller.workspace_bytes(pressure.PHASE), 1635910144)
        with patch.object(self.torch.cuda, 'empty_cache') as flush:
            with self.assertRaisesRegex(pressure.PressureRefused, 'cannot be repeated'):
                self.gate._calibrate(self.command, self.torch, self.controller)
            flush.assert_not_called()
        self.assertFalse(self.torch.cuda.is_initialized())

    def test_alias_or_changed_request_is_rejected_before_device_flush(self):
        for mutation in ('alias', 'request'):
            with self.subTest(mutation=mutation):
                if mutation == 'alias':
                    self.placement['blocker1']['ranges'][0]['address'] = self.placement['blocker0']['ranges'][0]['address']
                else:
                    self.gate.report['executions'][2]['request_sha256'] = 'changed-request'
                with patch.object(self.gate, '_placement', return_value=self.placement), \
                     patch.object(self.torch.cuda, 'empty_cache') as flush:
                    with self.assertRaises(pressure.PressureRefused):
                        self.gate._calibrate(self.command, self.torch, self.controller)
                    flush.assert_not_called()


class CommandTests(unittest.IsolatedAsyncioTestCase):
    """Actual controller/async GPU guard; CUDA APIs and storage are CPU fakes."""
    async def asyncSetUp(self):
        import torch
        from djinn.server import gpu_reservation, gpu_serialization
        self.torch = torch
        self.temporary = tempfile.TemporaryDirectory(prefix='r9w-pressure-command-')
        self.addCleanup(self.temporary.cleanup)
        self.gate = pressure.PressureGate(self.temporary.name)
        self.gate.bind(object(), SimpleNamespace(_sessions={}))
        self.plan = pressure.plan_pressure(self.gate.config, PlanningTests().memory(),
                                           PlanningTests().calibration(), 4*pressure.KV_BYTES)
        self.gate.report.update(prepared=True, plan=self.plan)
        self.controller = gpu_reservation.GpuReservationController(safety_margin_bytes=pressure.SAFETY_BYTES)
        self.controller.observe_workspace(pressure.PHASE, self.plan['phase_highwater_bytes'])
        self.lock = asyncio.Lock()
        self.owned = weakref.WeakSet()
        self.empty_calls = 0
        self.fail_empty_at = None
        self.miss_target = False
        class FakeTensor:
            def __init__(self, size):
                self.size = size
            def numel(self):
                return self.size
            def __setitem__(self, index, value):
                pass
        def empty(size, **kwargs):
            self.assertTrue(self.lock.locked())
            self.empty_calls += 1
            if self.fail_empty_at == self.empty_calls:
                raise RuntimeError('injected allocation failure')
            tensor = FakeTensor(size)
            self.owned.add(tensor)
            return tensor
        def memory():
            held = sum(t.numel() for t in self.owned)
            return dict(free=self.plan['basis_memory']['free']-held,
                        allocated=self.plan['basis_memory']['allocated']+held)
        def snapshot(tag, torch_arg, controller):
            self.assertTrue(self.lock.locked())
            row = dict(memory(), tag=tag, ballast_bytes=sum(t.numel() for t in self.gate._ballast),
                       controller=controller.stats())
            if self.miss_target and tag == 'ballast_allocated':
                row['free'] = self.plan['threshold_bytes']+1
            self.gate.report['snapshots'][tag] = row
            return row
        for target, name, kwargs in (
            (gpu_reservation, 'get_gpu_reservation_controller', dict(return_value=self.controller)),
            (gpu_serialization, '_lock', dict(new=self.lock)),
            (pressure, 'host_available_bytes', dict(return_value=64*pressure.GIB)),
            (torch, 'empty', dict(side_effect=empty)),
            (torch.cuda, 'is_available', dict(return_value=True)),
            (torch.cuda, 'mem_get_info', dict(side_effect=lambda _: (memory()['free'], 47729344512))),
            (torch.cuda, 'max_memory_allocated', dict(side_effect=lambda _: memory()['allocated'])),
            (torch.cuda, 'max_memory_reserved', dict(side_effect=lambda _: memory()['allocated'])),
            (torch.cuda, 'synchronize', dict(return_value=None)),
            (self.gate, '_snapshot', dict(side_effect=snapshot)),
        ):
            patcher = patch.object(target, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def test_actual_controller_guard_one_shot_and_idempotent_release(self):
        await self.gate.diagnostic({'op':'pressure_allocate'})
        self.assertTrue(self.gate.report['allocated'])
        self.assertEqual(sum(t.numel() for t in self.owned), self.plan['ballast_bytes'])
        self.assertGreater(self.controller.stats()['admitted'], 0)
        self.assertEqual(self.controller.workspace_bytes(pressure.PHASE), self.plan['phase_highwater_bytes'])
        self.assertFalse(self.lock.locked())
        first = await self.gate.diagnostic({'op':'pressure_release'})
        second = await self.gate.diagnostic({'op':'pressure_release'})
        self.assertEqual(first, second)
        self.assertEqual(len(self.owned), 0)
        self.assertIsNone(self.gate.report['failure'])
        self.assertFalse(self.torch.cuda.is_initialized())

    async def test_partial_allocation_failure_is_retained_then_cleaned(self):
        self.fail_empty_at = 2
        with self.assertRaisesRegex(RuntimeError, 'injected allocation failure'):
            await self.gate.diagnostic({'op':'pressure_allocate'})
        self.assertEqual(len(self.owned), 1)
        self.assertFalse(self.lock.locked())
        self.assertFalse(self.gate.report['allocated'])
        await self.gate.diagnostic({'op':'pressure_release'})
        self.assertEqual(len(self.owned), 0)
        self.assertIn('injected allocation failure', self.gate.report['failure']['error'])
        self.assertFalse(self.gate.observe()['commands'][0].get('completed', False))

    async def test_target_miss_prevents_retry_and_retains_failure(self):
        self.miss_target = True
        with self.assertRaisesRegex(pressure.PressureRefused, 'without retuning'):
            await self.gate.diagnostic({'op':'pressure_allocate'})
        calls = self.empty_calls
        with self.assertRaisesRegex(pressure.PressureRefused, 'one-shot'):
            await self.gate.diagnostic({'op':'pressure_allocate'})
        self.assertEqual(self.empty_calls, calls)
        await self.gate.diagnostic({'op':'pressure_release'})
        self.assertEqual(len(self.owned), 0)

    async def test_policy_drift_prevents_any_allocation(self):
        self.controller.observe_workspace(pressure.PHASE, self.plan['phase_highwater_bytes']+1)
        with self.assertRaisesRegex(pressure.PressureRefused, 'policy drift'):
            await self.gate.diagnostic({'op':'pressure_allocate'})
        self.assertEqual(self.empty_calls, 0)
        self.assertFalse(self.lock.locked())


if __name__ == '__main__':
    unittest.main()
