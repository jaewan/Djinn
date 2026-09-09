"""CPU-only controls. Every CUDA method used by controller tests is fake."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pressure_probe as probe


class PlanningTests(unittest.TestCase):
    def test_fixed_real_qwen_geometry_and_batched_copy(self):
        config = probe.ProbeConfig()
        self.assertEqual(probe.KV_BYTES, 469819392)
        self.assertEqual(config.geometry()["copy_shape"], [8, 4, 8193, 128])
        self.assertEqual(config.copy_bytes, 3758555136)
        self.assertEqual(config.blocker_bytes, 1879277568)

    def test_planned_before_and_after_below_40_gib(self):
        config = probe.ProbeConfig()
        # Declared illustrative memory observations, not measurements from a GPU.
        memory = dict(total=47729344512, free=45000000000,
                      allocated=config.blocker_bytes)
        plan = probe.pressure_plan(config, memory)
        self.assertLessEqual(plan["before_live_bound"], 40 * probe.GIB)
        self.assertLessEqual(plan["after_live_bound"], 40 * probe.GIB)
        self.assertLess(plan["expected_free_bytes"], plan["threshold_bytes"])
        self.assertGreater(plan["expected_free_bytes"], probe.SAFETY_BYTES)
        probe.pressure_ready(config, dict(free=plan["expected_free_bytes"], allocated=plan["before_live_bound"]))

    def test_one_image_ampleroom_fixture_can_exceed_live_ceiling(self):
        config = replace(probe.ProbeConfig(), blocker_images=1, copy_batch_size=1)
        with self.assertRaisesRegex(probe.ProbeRefused, "ballast|ceiling"):
            probe.pressure_plan(config, dict(free=46_000_000_000, allocated=probe.KV_BYTES))

    def test_pressure_must_not_be_retuned_after_actual_target_miss(self):
        config = probe.ProbeConfig()
        with self.assertRaisesRegex(probe.ProbeRefused, "do not retune"):
            probe.pressure_ready(config, dict(free=config.copy_bytes + probe.SAFETY_BYTES,
                                             allocated=1))

    def test_host_and_setup_bounds_refuse_before_allocating(self):
        config = probe.ProbeConfig()
        memory = dict(allocated=0, free=44 * probe.GIB)
        setup = probe.setup_plan(config, memory, 32 * probe.GIB)
        self.assertLess(setup["host_peak_bound"], config.max_host_bytes)
        self.assertEqual(setup["host_pinned_reserved_bound"], int(10.5 * probe.GIB))
        self.assertEqual(setup["host_logical_payload_bytes"], 12 * probe.KV_BYTES)
        with self.assertRaisesRegex(probe.ProbeRefused, "host budget"):
            probe.setup_plan(replace(config, max_host_bytes=8 * probe.GIB), memory, 32 * probe.GIB)
        with self.assertRaisesRegex(probe.ProbeRefused, "host available"):
            probe.setup_plan(config, memory, 4 * probe.GIB)
        with self.assertRaisesRegex(probe.ProbeRefused, "driver headroom"):
            probe.setup_plan(config, dict(allocated=0, free=probe.GIB), 32 * probe.GIB)

    def test_invalid_geometry_and_bytes(self):
        for changes in ({"blocker_images": 0}, {"copy_batch_size": 9}, {"device": 1},
                        {"copy_batch_size": True}, {"target_shortfall_bytes": 1},
                        {"ballast_chunk_bytes": 123}):
            with self.subTest(changes=changes), self.assertRaises(probe.ProbeRefused):
                replace(probe.ProbeConfig(), **changes).validate()

    def test_dryrun_has_no_torch_or_cuda_import_or_output_mutation(self):
        source = ("import runpy,sys; "
                  f"sys.argv=['pressure_probe.py','--output','/not-created-r9v']; "
                  f"runpy.run_path({str(Path(probe.__file__))!r},run_name='__main__')")
        result = subprocess.run([sys.executable, "-B", "-c", source], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["execute"])
        # Module imports are independently witnessed rather than inferred from exit.
        source = (f"import runpy,sys; runpy.run_path({str(Path(probe.__file__))!r}); "
                  "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", source], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class EvidenceTests(unittest.TestCase):
    def test_range_overlap_counts_union_not_aliases(self):
        a = [{"address": 100, "bytes": 100}, {"address": 120, "bytes": 50}]
        b = [{"address": 150, "bytes": 100}, {"address": 150, "bytes": 100}]
        self.assertEqual(probe.overlap_bytes(a, b), 50)
        self.assertEqual(probe.overlap_bytes(a, [{"address": 200, "bytes": 10}]), 0)

    def test_fresh_driver_allocation_is_not_reuse_even_with_same_address(self):
        ranges = [{"address": 100, "bytes": 100}]
        before = dict(allocated=0, reserved=100, free=1000, num_device_alloc=2, num_device_free=0)
        during = dict(allocated=100, reserved=200, free=900, num_device_alloc=3, num_device_free=0)
        self.assertFalse(probe.reuse_evidence(ranges, ranges, before, during, before)["observed"])

    def test_pointer_reuse_also_requires_no_driver_release(self):
        ranges = [{"address": 100, "bytes": 100}]
        before = dict(allocated=0, reserved=100, free=1000, num_device_alloc=2, num_device_free=0)
        during = dict(before, allocated=100)
        self.assertTrue(probe.reuse_evidence(ranges, ranges, before, during, before)["observed"])
        during["num_device_free"] = 1
        self.assertFalse(probe.reuse_evidence(ranges, ranges, before, during, before)["observed"])

    def test_pattern_checks_every_position_and_depends_on_leaf_and_seed(self):
        import torch
        self.assertFalse(torch.cuda.is_initialized())
        shape = [1, 1, 3, 7]
        actual = probe.pattern_tensor(torch, shape, 4, 7)
        expected = torch.tensor([((i % 251 + (7 * 31 + 4 * 17) % 251) % 251) - 125
                                 for i in range(21)], dtype=torch.float16).reshape(shape)
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(torch.equal(actual, probe.pattern_tensor(torch, shape, 5, 7)))
        self.assertFalse(torch.equal(actual, probe.pattern_tensor(torch, shape, 4, 8)))
        actual.flatten()[10] += 1
        self.assertFalse(torch.equal(actual, expected))
        self.assertFalse(torch.cuda.is_initialized())

    def test_full_content_checker_hashes_all_elements_and_rejects_interior_change(self):
        import torch
        with patch.multiple(probe, LAYERS=1, KV_HEADS=1, TOKENS=3, HEAD_DIM=2), \
                patch.object(torch.Tensor, "is_pinned", lambda tensor: True):
            cache = ((probe.pattern_tensor(torch, [1, 1, 3, 2], 0, 4),
                      probe.pattern_tensor(torch, [1, 1, 3, 2], 1, 4)),)
            result = probe.check_contents(torch, cache, batch=1, seed=4, location="host")
            self.assertEqual(len(result["leaves"]), 2)
            self.assertEqual(result["leaves"][0]["actual_sha256"], result["leaves"][0]["expected_sha256"])
            cache[0][0].flatten()[3] += 1
            with self.assertRaisesRegex(probe.ProbeRefused, "full KV content"):
                probe.check_contents(torch, cache, batch=1, seed=4, location="host")
        self.assertFalse(torch.cuda.is_initialized())

    def test_runtime_accounting_and_singleton_seams_restore_after_failure(self):
        import torch
        import djinn.backend.runtime.unified_vmu as vmu
        import djinn.server.host_swap_pool_v2 as pools
        import djinn.server.gpu_reservation as reservations
        bindings = (vmu.get_vmu, pools._global_swap_pool, reservations._controller)
        self.assertFalse(torch.cuda.is_initialized())
        with patch.object(torch.cuda, "is_available", lambda: False):
            with self.assertRaisesRegex(RuntimeError, "synthetic body"):
                with probe.runtime_fixture(probe.ProbeConfig(), []) as (manager, pool, controller, facade):
                    self.assertEqual(len(facade.registrations), 1)
                    self.assertIs(pools._global_swap_pool, pool)
                    self.assertIs(reservations._controller, controller)
                    self.assertEqual(vmu._global_vmus, {})
                    raise RuntimeError("synthetic body")
        self.assertEqual((vmu.get_vmu, pools._global_swap_pool, reservations._controller), bindings)
        self.assertFalse(torch.cuda.is_initialized())

    def test_cli_seals_completed_events_and_preserves_synthetic_failure(self):
        from OSDI_Evaluation.resubmission_fleet.quick_pilot import monitor
        from OSDI_Evaluation.resubmission_fleet.fleet_common import verify
        async def fake_run(config, emit):
            emit("synthetic_cpu_only_failure")
            return dict(schema="r9v-pressure-probe/1", qualified=False, failure="injected; no GPU work")
        with tempfile.TemporaryDirectory(prefix="r9v-pressure-cpu-") as tmp:
            output = Path(tmp) / "new"
            with patch.dict("os.environ", {"DJINN_MONITOR_ANCHOR_NS": "0", "DJINN_MONITOR_EVENT_LOG": "unused"}), \
                    patch.object(monitor, "emit_child_event"), patch.object(probe, "run_probe", fake_run):
                self.assertEqual(probe.main(["--output", str(output), "--execute"]), 1)
            verify(output)
            events = [json.loads(line)["event"] for line in (output / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["worker_body_begin", "synthetic_cpu_only_failure", "worker_body_complete"])
            self.assertEqual(json.loads((output / "result.json").read_text())["failure"], "injected; no GPU work")


class FakeCuda:
    def __init__(self, before, after, fail=False, available=True):
        self.free, self.after = before, after
        self.fail, self.available = fail, available
        self.calls = []

    def is_available(self):
        self.calls.append("available")
        return self.available

    def mem_get_info(self, device):
        self.calls.append("free")
        return self.free, 10000

    def device(self, device):
        return nullcontext()

    def empty_cache(self):
        self.calls.append("empty_cache")
        if self.fail:
            raise RuntimeError("synthetic reclaim failure")
        self.free = self.after

    def max_memory_allocated(self, device):
        return 200

    def max_memory_reserved(self, device):
        return 400


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(probe.__file__).resolve().parents[3] / "djinn/server/gpu_reservation.py"
        spec = importlib.util.spec_from_file_location("r9v_cpu_controller", path)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    def test_discriminating_actual_controller_branches_without_real_cuda(self):
        cases = [(1000, 1000, False, True, 0), (300, 300, False, True, 0),
                 (299, 299, False, False, 1), (250, 350, False, True, 1),
                 (250, 299, False, False, 1), (250, 250, False, False, 1),
                 (250, 999, True, False, 1)]
        for before, after, fail, admitted, flushes in cases:
            with self.subTest(before=before, after=after, fail=fail):
                cuda = FakeCuda(before, after, fail)
                with patch.object(self.module, "torch", SimpleNamespace(cuda=cuda)):
                    controller = self.module.GpuReservationController(safety_margin_bytes=100)
                    launches = 0
                    try:
                        with controller.reservation(phase="restore", required_bytes=200):
                            launches += 1
                    except self.module.GpuReservationRejected:
                        self.assertFalse(admitted)
                    self.assertEqual(launches, int(admitted))
                    self.assertEqual(cuda.calls.count("empty_cache"), flushes)
                    self.assertEqual(controller.stats()["active"], 0)
                    self.assertEqual(controller.stats()["cache_reclaim_errors"], int(fail))

    def test_highwater_and_margin_cannot_be_erased_by_small_copy_or_projection(self):
        controller = self.module.GpuReservationController()
        controller.observe_workspace("llm_prefill", 8011317760)
        controller.observe_workspace("prefill", 1635910144)
        controller.observe_workspace("restore", 99 * probe.GIB)
        self.assertEqual(controller.workspace_bytes("prefill"), 8011317760)
        self.assertEqual(controller.workspace_bytes("decode"), 768 * probe.MIB)
        self.assertEqual(controller.safety_margin_bytes, probe.SAFETY_BYTES)
        self.assertEqual(max(controller.workspace_bytes("prefill"), 152064 * 6), 8011317760)

    def test_admitted_body_failure_releases_active_ledger(self):
        with patch.object(self.module, "torch", SimpleNamespace(cuda=FakeCuda(1000, 1000))):
            controller = self.module.GpuReservationController(safety_margin_bytes=100)
            with self.assertRaisesRegex(RuntimeError, "body failed"):
                with controller.reservation(phase="restore", required_bytes=200):
                    raise RuntimeError("body failed")
            self.assertEqual(controller.stats()["active"], 0)

    def test_cpu_branch_calls_no_driver_method(self):
        cuda = FakeCuda(0, 0, available=False)
        with patch.object(self.module, "torch", SimpleNamespace(cuda=cuda)):
            with self.module.GpuReservationController().reservation(phase="restore", required_bytes=200):
                pass
        self.assertEqual(cuda.calls, ["available"])


if __name__ == "__main__":
    unittest.main()
