"""CPU-only saved-capture mutations; no model weights or GPU initialization."""
import copy
import unittest

import torch

from contract import MODELS, SCHEMA, protocol, reduce_capture, expected_buffer_inventory, expected_parameter_names


def fixture():
    frozen = protocol()
    tensors = {"native_A": torch.tensor([[1., 2., 3.]], dtype=torch.float16),
               "native_B": torch.tensor([[3., 1., 2.]], dtype=torch.float16)}
    tensors.update(native_A_repeat=tensors["native_A"].clone(), native_B_repeat=tensors["native_B"].clone(),
                   A1=tensors["native_A"].clone(), A2=tensors["native_A"].clone(), B=tensors["native_B"].clone())
    native = {"models": copy.deepcopy(MODELS), "input_ids": list(frozen["input_ids"]),
              "dtype": "float16", "attention": "eager", "outputs": {"A": "native_A", "B": "native_B"},
              "repeats": {"A": "native_A_repeat", "B": "native_B_repeat"}}
    tick = 1
    def interval():
        nonlocal tick
        tick += 10
        return {"start_ns": tick, "end_ns": tick + 1}

    def observation(active=None, forward=0, copied=0, loaded=(), live=0, detached=(), retired=0):
        models = {}
        for key in set(detached) | ({active} if active else set()):
            identity = MODELS[key]
            resident = key == active
            models[key] = dict(identity, dtype="torch.float16", attention="eager", instance=key,
                parameters=[{"name": name, "bytes": 10, "device": "cuda:0" if resident else "cpu",
                             "pointer": 100 if resident else 200, "storage": 1 if resident else 2,
                             "ring_bound": resident} for name in sorted(expected_parameter_names(identity["name"]))],
                buffers=[dict(expected, device="cuda:0" if resident else "cpu", pointer=300, storage=3, ring_bound=False)
                         for expected in expected_buffer_inventory(identity["name"]).values()])
        return {"worker_pid": 1000, "worker_start_ticks": 456, "forward_count": forward,
                "models": models, "ring_storage": 1 if loaded else None,
                "ring_capacity_bytes": frozen["ring_capacity_bytes"],
                "registrations": {active: {"aligned_footprint_bytes": int(.25 * 1024 ** 3),
                    "allocation_payload_bytes": int(.25 * 1024 ** 3),
                    "allocation_intervals": [[0, int(.25 * 1024 ** 3)]],
                    "allocation_start": 0, "allocation_end": int(.25 * 1024 ** 3),
                    "allocation_count": 1, "streaming_slot_count": 0, "streamed_bytes": 0}} if active else {},
                "cached_fingerprints": [active] if active else [], "live_state_entries": live,
                "loads": [{"name": MODELS[k]["name"], "revision": MODELS[k]["revision"]} for k in loaded],
                "h2d_ring_bytes": copied * 10, "copy_count": copied,
                "d2h_ring_bytes": retired * 10, "d2h_copy_count": retired}

    initial = observation()
    a_ready = observation("A", copied=1, loaded=("A",))
    a_done = observation("A", forward=1, copied=1, loaded=("A",))
    live = observation("A", forward=2, copied=1, loaded=("A",), live=1)
    a_closed = observation("A", forward=2, copied=1, loaded=("A",))
    a_retired = observation(forward=2, copied=1, loaded=("A",), detached=("A",), retired=1)
    b_ready = observation("B", forward=2, copied=2, loaded=("A", "B"), detached=("A",), retired=1)
    b_done = observation("B", forward=3, copied=2, loaded=("A", "B"), detached=("A",), retired=1)
    b_retired = observation(forward=3, copied=2, loaded=("A", "B"), detached=("A", "B"), retired=2)
    a2_ready = observation("A", forward=3, copied=3, loaded=("A", "B"), detached=("B",), retired=2)
    a2_done = observation("A", forward=4, copied=3, loaded=("A", "B"), detached=("B",), retired=2)
    final = observation(forward=4, copied=3, loaded=("A", "B"), detached=("A", "B"), retired=3)
    report = {"schema": SCHEMA, "completed": True, "source_unchanged": True,
              "client_visible_gpus": 0, "client_cuda_initialized": False, "initial": initial,
              "executions": [], "registrations": [], "switches": [], "controls": {},
              "final": final, "copies": [{"bytes": 10}] * 3, "d2h_copies": [{"bytes": 10}] * 3}
    for label, key, before, after in (("A1", "A", a_ready, a_done), ("B", "B", b_ready, b_done),
                                      ("A2", "A", a2_ready, a2_done)):
        report["executions"].append({"label": label, "model": key, "fingerprint": key,
            "output": label, "before": before, "after": after, "interval": interval(), "close": {"status": "success"}})
    for key, before, after in (("A", initial, a_ready), ("B", a_retired, b_ready)):
        report["registrations"].append({"model": key, "before": before, "after": after, "interval": interval()})
    for label, action, key, before, after in (("retire_A1", "retire", "A", a_closed, a_retired),
            ("retire_B", "retire", "B", b_done, b_retired),
            ("reactivate_A", "reactivate", "A", b_retired, a2_ready),
            ("retire_A2", "retire", "A", a2_done, final)):
        report["switches"].append({"label": label, "action": action, "fingerprint": key,
            "before": before, "after": after, "interval": interval(),
            "response": {"status": "success", "fingerprint": key, "action": action, "turnover": {"retired": True}}})
    report["controls"]["live_state"] = {"fingerprint": "A", "before": live, "after": copy.deepcopy(live),
        "interval": interval(), "close": {"status": "success"},
        "response": {"status": "error", "code": "RING_TURNOVER_BUSY"}}
    report["controls"]["stale_model"] = {"fingerprint": "A", "before": a_retired, "after": copy.deepcopy(a_retired),
        "interval": interval(), "response": {"status": "error", "code": "RING_MODEL_RETIRED", "message": "retired"},
        "close": {"status": "success"}, "decoded_wire_response": {"message_type": 6, "status": "error",
        "metrics": {"error_code": "RING_MODEL_RETIRED"}, "message": "retired", "result": None}}
    # Real captures are independent snapshots, not shared references.
    return copy.deepcopy(report), native, frozen, tensors


class ReductionTests(unittest.TestCase):
    def setUp(self):
        self.report, self.native, self.frozen, self.tensors = fixture()

    def reduce(self):
        return reduce_capture(self.report, self.native, self.frozen, self.tensors.__getitem__)

    def assertFails(self, name):
        result = self.reduce()
        self.assertFalse(result["qualified"])
        self.assertFalse(result["checks"][name], result)

    def test_clean_fixture_qualifies(self):
        result = self.reduce()
        self.assertTrue(result["qualified"], result)
        self.assertEqual(result["fail_count"], 0)
        self.assertFalse(result["comparison"])
        self.assertFalse(result["physical_device_oversubscription"])

    def test_changed_output(self):
        self.tensors["A2"][0, 1] = 9
        self.assertFails("output_A2")

    def test_empty_output(self):
        self.tensors["A1"] = torch.empty(0, dtype=torch.float16)
        self.assertFails("output_A1")

    def test_nonfinite_output(self):
        self.tensors["B"][0, 0] = float("nan")
        self.assertFails("output_B")

    def test_same_argmax_is_not_sufficient(self):
        self.tensors["A2"][0, 0] = .5
        self.assertEqual(self.tensors["A2"].argmax(), self.tensors["native_A"].argmax())
        self.assertFails("output_A2")

    def test_wrong_dtype(self):
        self.tensors["A2"] = self.tensors["A2"].float()
        self.assertFails("output_A2")

    def test_native_repeat_disagreement(self):
        self.tensors["native_A_repeat"][0, 1] = 3
        self.assertFails("native_repeat_A")

    def test_insensitive_fixture(self):
        self.tensors["native_B"] = self.tensors["native_A"].clone()
        self.assertFails("model_selection_sensitive")

    def test_unknown_reference(self):
        self.native["outputs"]["A"] = "absent"
        self.assertFails("output_A1")

    def test_model_revision(self):
        self.report["executions"][0]["after"]["models"]["A"]["revision"] = "main"
        self.assertFails("resident_binding_A1")

    def test_native_revision(self):
        self.native["models"]["A"]["revision"] = "main"
        self.assertFails("native_identity")

    def test_missing_execution(self):
        self.report["executions"].pop()
        self.assertFails("sequence")

    def test_extra_execution(self):
        self.report["executions"].append(copy.deepcopy(self.report["executions"][0]))
        self.assertFails("sequence")

    def test_swapped_execution(self):
        self.report["executions"][:2] = reversed(self.report["executions"][:2])
        self.assertFails("sequence")

    def test_ring_not_bound(self):
        self.report["executions"][0]["after"]["models"]["A"]["parameters"][0]["ring_bound"] = False
        self.assertFails("resident_binding_A1")

    def test_stale_retired_alias(self):
        self.report["switches"][0]["after"]["models"]["A"]["parameters"][0]["ring_bound"] = True
        self.assertFails("physical_detachment_retire_A1")

    def test_device_parameter_after_retirement(self):
        self.report["switches"][0]["after"]["models"]["A"]["parameters"][0]["device"] = "cuda:0"
        self.assertFails("physical_detachment_retire_A1")

    def test_device_buffer_after_retirement(self):
        self.report["switches"][0]["after"]["models"]["A"]["buffers"][0]["device"] = "cuda:0"
        self.assertFails("physical_detachment_retire_A1")

    def test_cpu_buffer_after_reactivation(self):
        self.report["executions"][2]["after"]["models"]["A"]["buffers"][0]["device"] = "cpu"
        self.assertFails("resident_binding_A2")

    def test_cpu_buffer_before_reactivated_execution(self):
        self.report["switches"][2]["after"]["models"]["A"]["buffers"][0]["device"] = "cpu"
        self.assertFails("reactivated_old_host_module")

    def test_empty_buffer_inventory(self):
        self.report["executions"][2]["after"]["models"]["A"]["buffers"] = []
        self.assertFails("resident_binding_A2")

    def test_missing_buffer_inventory_member(self):
        self.report["executions"][2]["after"]["models"]["A"]["buffers"].pop()
        self.assertFails("resident_binding_A2")

    def test_duplicate_buffer_preserves_count_but_fails(self):
        buffers = self.report["executions"][2]["after"]["models"]["A"]["buffers"]
        buffers[-1] = copy.deepcopy(buffers[0])
        self.assertFails("resident_binding_A2")

    def test_wrong_buffer_shape(self):
        self.report["executions"][2]["after"]["models"]["A"]["buffers"][0]["shape"] = [1]
        self.assertFails("resident_binding_A2")

    def test_wrong_buffer_classification(self):
        self.report["executions"][2]["after"]["models"]["A"]["buffers"][0]["persistent"] = True
        self.assertFails("resident_binding_A2")

    def test_missing_parameter_inventory_member(self):
        self.report["executions"][2]["after"]["models"]["A"]["parameters"].pop()
        self.assertFails("resident_binding_A2")

    def test_duplicate_parameter_preserves_count_but_fails(self):
        parameters = self.report["executions"][2]["after"]["models"]["A"]["parameters"]
        parameters[-1] = copy.deepcopy(parameters[0])
        self.assertFails("resident_binding_A2")

    def test_no_retirement_movement(self):
        self.report["switches"][0]["after"]["d2h_ring_bytes"] = 0
        self.assertFails("retirement_moved_bytes_retire_A1")

    def test_missing_retirement_copy(self):
        self.report["d2h_copies"].pop()
        self.assertFails("all_d2h_copies_recorded")

    def test_stranded_registration(self):
        self.report["switches"][0]["after"]["registrations"] = {"A": {}}
        self.assertFails("physical_detachment_retire_A1")

    def test_active_cache_after_retirement(self):
        self.report["switches"][0]["after"]["cached_fingerprints"] = ["A"]
        self.assertFails("physical_detachment_retire_A1")

    def test_live_retirement_success(self):
        self.report["controls"]["live_state"]["response"]["status"] = "success"
        self.assertFails("live_state_refused")

    def test_live_control_not_live(self):
        self.report["controls"]["live_state"]["before"]["live_state_entries"] = 0
        self.assertFails("live_state_refused")

    def test_live_control_wrong_error(self):
        self.report["controls"]["live_state"]["response"]["code"] = "RING_TURNOVER_UNKNOWN"
        self.assertFails("live_state_refused")

    def test_live_control_mutates_binding(self):
        self.report["controls"]["live_state"]["after"]["models"]["A"]["parameters"][0]["pointer"] = 42
        self.assertFails("live_state_no_mutation")

    def test_live_control_mutates_buffer(self):
        self.report["controls"]["live_state"]["after"]["models"]["A"]["buffers"][0]["pointer"] = 42
        self.assertFails("live_state_no_mutation")

    def test_live_control_executes(self):
        self.report["controls"]["live_state"]["after"]["forward_count"] += 1
        self.assertFails("live_state_no_mutation")

    def test_live_close_failure(self):
        self.report["controls"]["live_state"]["close"]["status"] = "error"
        self.assertFails("live_state_refused")

    def test_stale_succeeds(self):
        self.report["controls"]["stale_model"]["response"]["status"] = "success"
        self.assertFails("stale_wire_refused")

    def test_stale_executes_then_refuses(self):
        self.report["controls"]["stale_model"]["after"]["forward_count"] += 1
        self.assertFails("stale_no_execution")

    def test_stale_error_is_not_typed(self):
        self.report["controls"]["stale_model"]["response"].pop("code")
        self.assertFails("stale_wire_refused")

    def test_stale_close_failure(self):
        self.report["controls"]["stale_model"]["close"]["status"] = "error"
        self.assertFails("stale_close_success")

    def test_stale_decoded_success_cannot_hide_behind_normalized_error(self):
        self.report["controls"]["stale_model"]["decoded_wire_response"]["status"] = "success"
        self.assertFails("stale_decoded_wire_consistent")

    def test_stale_decoded_code_cannot_disagree(self):
        self.report["controls"]["stale_model"]["decoded_wire_response"]["metrics"]["error_code"] = "UNRELATED"
        self.assertFails("stale_decoded_wire_consistent")

    def test_stale_decoded_result_must_be_absent(self):
        self.report["controls"]["stale_model"]["decoded_wire_response"]["result"] = "unexpected_stale_tensor.pt"
        self.assertFails("stale_decoded_wire_consistent")

    def test_stale_generic_error_representation_is_accepted(self):
        stale = self.report["controls"]["stale_model"]
        stale["decoded_wire_response"] = {"message_type": 255, "response": copy.deepcopy(stale["response"])}
        self.assertTrue(self.reduce()["qualified"])

    def test_stale_generic_error_representation_must_match(self):
        stale = self.report["controls"]["stale_model"]
        stale["decoded_wire_response"] = {"message_type": 255, "response": copy.deepcopy(stale["response"])}
        stale["decoded_wire_response"]["response"]["code"] = "UNRELATED"
        self.assertFails("stale_decoded_wire_consistent")

    def test_stale_unknown_wire_type_refused(self):
        self.report["controls"]["stale_model"]["decoded_wire_response"]["message_type"] = 0
        self.assertFails("stale_decoded_wire_consistent")

    def test_reload_instead_of_reactivation(self):
        self.report["final"]["loads"].append(copy.deepcopy(self.report["final"]["loads"][0]))
        self.assertFails("one_load_each")

    def test_new_module_instead_of_retained(self):
        self.report["switches"][2]["after"]["models"]["A"]["instance"] = "new"
        self.assertFails("reactivated_old_host_module")

    def test_no_reactivation_copies(self):
        self.report["switches"][2]["after"]["h2d_ring_bytes"] = self.report["switches"][2]["before"]["h2d_ring_bytes"]
        self.assertFails("reactivation_moved_bytes")

    def test_copy_count_mismatch(self):
        self.report["copies"].pop()
        self.assertFails("all_copies_recorded")

    def test_zero_copy_bytes(self):
        self.report["copies"][0]["bytes"] = 0
        self.assertFails("all_copies_recorded")

    def test_worker_restart(self):
        self.report["executions"][2]["after"]["worker_start_ticks"] += 1
        self.assertFails("same_worker_and_ring")

    def test_new_ring(self):
        self.report["executions"][2]["after"]["ring_storage"] = 2
        self.assertFails("same_worker_and_ring")

    def test_no_aggregate_pressure(self):
        for row in self.report["executions"]:
            row["after"]["registrations"][row["fingerprint"]]["aligned_footprint_bytes"] = 1
        self.assertFails("individual_fit_aggregate_pressure")

    def test_one_model_does_not_fit(self):
        self.report["executions"][0]["after"]["registrations"]["A"]["aligned_footprint_bytes"] = 2 ** 40
        self.assertFails("resident_binding_A1")

    def test_overlapping_allocations(self):
        reg = self.report["executions"][0]["after"]["registrations"]["A"]
        reg["allocation_intervals"].append(reg["allocation_intervals"][0][:])
        self.assertFails("resident_binding_A1")

    def test_unaccounted_slot(self):
        self.report["executions"][0]["after"]["registrations"]["A"]["streaming_slot_count"] = 1
        self.assertFails("resident_binding_A1")

    def test_config_drift(self):
        self.frozen["ring_capacity_bytes"] += 1
        self.assertFails("protocol")

    def test_source_drift(self):
        self.report["source_unchanged"] = False
        self.assertFails("source_stable")

    def test_unseparated_or_missing_registration_interval(self):
        self.report["registrations"][0]["interval"] = None
        self.assertFails("registration_intervals")

    def test_backward_execution_clock(self):
        self.report["executions"][0]["interval"] = {"start_ns": 42, "end_ns": 1}
        self.assertFails("execution_interval_A1")

    def test_nan_switch_clock(self):
        self.report["switches"][0]["interval"]["start_ns"] = float("nan")
        self.assertFails("switch_interval_retire_A1")

    def test_wrong_switch_receipt(self):
        self.report["switches"][0]["response"]["fingerprint"] = "B"
        self.assertFails("wire_receipt_retire_A1")

    def test_switch_performs_forward(self):
        self.report["switches"][0]["after"]["forward_count"] += 1
        self.assertFails("switch_interval_retire_A1")

    def test_missing_retirement(self):
        self.report["switches"].pop()
        self.assertFails("switch_sequence")

    def test_failed_close(self):
        self.report["executions"][2]["close"]["status"] = "error"
        self.assertFails("close_A2")

    def test_final_state_leak(self):
        self.report["final"]["live_state_entries"] = 1
        self.assertFails("final_cleanup")

    def test_final_B_parameter_on_device(self):
        self.report["final"]["models"]["B"]["parameters"][0]["device"] = "cuda:0"
        self.assertFails("final_retained_models_detached")

    def test_final_B_buffer_on_device(self):
        self.report["final"]["models"]["B"]["buffers"][0]["device"] = "cuda:0"
        self.assertFails("final_retained_models_detached")

    def test_final_missing_B(self):
        self.report["final"]["models"].pop("B")
        self.assertFails("final_retained_models_detached")

    def test_final_B_incomplete_parameters(self):
        self.report["final"]["models"]["B"]["parameters"].pop()
        self.assertFails("final_retained_models_detached")

    def test_gpu_client(self):
        self.report["client_cuda_initialized"] = True
        self.assertFails("gpu_free_client")

    def test_incomplete_capture(self):
        self.report["completed"] = False
        self.assertFails("acquisition_complete")

    def test_empty_report_is_reduced_not_accepted(self):
        self.report = {}
        self.assertFails("acquisition_complete")


if __name__ == "__main__":
    unittest.main()
