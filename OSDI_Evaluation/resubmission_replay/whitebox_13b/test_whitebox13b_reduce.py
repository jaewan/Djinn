"""Independent reducer fixtures: no acquisition/adapter/verdict imports.

The positive matrix is assembled from the written contract, including every
cut and full output, before well-formed evidence is mutated. These synthetic
controls test acceptance logic; they are not actual-model execution evidence.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import unittest

import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b import reduce as reducer


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def independent_scope():
    return {"schema": "whitebox13b-scope/1", "profile": "tiny_cpu", "submitted_revision": None,
        "model": {"model_id": "random-llama-40layer-fixture", "revision": None, "snapshot": None,
            "architecture": "llama", "layers": 40, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 4, "vocab_size": 128,
            "pretraining_tp": 1, "seed": 7},
        "execution": {"parameter_dtype": "float32", "output_dtype": "float32", "attention": "eager",
            "use_cache": False, "batch": 1, "eval": True, "grad_enabled": False},
        "sequence_length": 7,
        "inputs": {"recipient_ids": [1, 4, 9, 2, 8, 3, 10], "donor_ids": [1, 4, 9, 2, 8, 3, 11],
            "attention_mask": [1] * 7, "position_ids": list(range(7)), "tokenizer_identity": None,
            "construction": {"kind": "fixed_integer_fixture",
                "description": "Frozen integer IDs for random tiny weights; no tokenizer or application claim"}},
        "cut_counts": [1, 10, 20, 30, 39], "cuts_zero_based": [0, 9, 19, 29, 38],
        "expected_output_shape": [1, 7, 128], "expected_saved_output_count": 75,
        "numerical": {"native_repeats": 2, "atol": 1e-6, "rtol": 1e-5, "require_intervention_effect": True},
        "resources": {"host_state_capacity_bytes": 16 * 1024**2, "worker_host_limit_bytes": 4 * 1024**3,
            "client_host_limit_bytes": 1024**3, "device_limit_bytes": 0, "device_headroom_bytes": 0,
            "evidence_limit_bytes": 64 * 1024**2, "text_capacity_bytes": 0, "data_capacity_bytes": 0,
            "stack_capacity_bytes": 0, "ring_capacity_bytes": 0, "placement": "cpu",
            "execution_profile": "cpu_structural"},
        "capture_semantics": "full_forward_then_publish_checkpoint_not_early_stop",
        "endpoint": "complete_final_logits_materialized_on_CPU",
        "updates": ["identity", "donor_all_channels", "identity_after_patch"],
        "actual_model_qualified": False, "performance_comparison": False}


def independent_fixture():
    scope = independent_scope()
    observed = {key: scope["model"][key] for key in ("architecture", "layers", "hidden_size",
        "intermediate_size", "num_attention_heads", "num_key_value_heads", "vocab_size", "pretraining_tp", "revision")}
    observed.update({"class": "LlamaForCausalLM", "parameter_dtype": "torch.float32", "device": "cpu",
                     "attention": "eager", "training_modules": 0})
    report = {"schema": "whitebox13b-acquisition/1", "scope": scope, "scope_sha256": digest(scope),
        "profile": "tiny_cpu", "completed": True, "rows": [], "start_ns": 1, "end_ns": 100000,
        "actual_model_qualified": False, "public_path_qualified": False,
        "physical_reclamation_qualified": False, "performance_comparison": False,
        "environment": {"transformers": "4.44.2", "device": "cpu", "cuda_initialized": False, "dtype": "float32"},
        "memory": {"rss_bytes": 128 * 1024**2, "peak_rss_bytes": 129 * 1024**2}}
    payload = {}
    for cut in (1, 10, 20, 30, 39):
        case = f"cut-{cut:02d}"
        owner = "whitebox-" + case
        handles = {"production_recipient": {"schema": "recipient-continuation/1", "id": case + "-recipient"},
            "production_donor": {"schema": "recipient-continuation/1", "id": case + "-donor"},
            "retained_recipient": "checkpoint-0", "retained_donor": "checkpoint-1"}
        row = {"case_id": case, "cut_count": cut, "cut_zero_based": cut - 1, "owner": owner,
            "model_identity": deepcopy(scope["model"]), "observed_model": deepcopy(observed),
            "handles": handles, "outputs": {}, "states": {}, "lifecycle": [], "controls": [],
            "endpoint": scope["endpoint"], "capture_semantics": scope["capture_semantics"],
            "diagnostics_outside_stage_clocks": True, "start_ns": cut * 1000}
        clock = [row["start_ns"] + 10]
        identity = torch.arange(896, dtype=torch.float32).reshape(1, 7, 128) / 4096 + cut / 100
        patched = identity.clone()
        patched[:, -1, :] += 1
        donor_prompt = identity + 2

        def event(arm, operation, phase, *, output=None):
            start = clock[0]
            clock[0] += 10
            if arm:
                row["lifecycle"].append({"arm": arm, "operation": operation, "owner": owner,
                    "start_ns": start, "end_ns": start + 2, "observation_stage": phase})
            if output:
                native = output.startswith("native")
                target = donor_prompt if output.endswith("donor_capture") else patched if output in (
                    "native_donor_1", "native_donor_2", "production_donor", "retained_donor") else identity
                filename = case + "_" + output + ".pt"
                payload[filename] = target.clone()
                full = native or operation in ("capture", "donor_capture")
                meta = {"tensor_file": filename, "visits": [f"block:{i}" for i in range(0 if full else cut, 40)]
                        + ["final_norm", "lm_head"], "input_kind": "donor" if output.endswith("donor_capture") else "recipient",
                    "start_ns": start, "output_ready_ns": start + 2, "cpu_materialized_ns": start + 3,
                    "evidence_durable_ns": start + 4, "shape": [1, 7, 128], "dtype": "torch.float32", "bytes": 3584,
                    "grad_enabled": False, "transport": "in_process_component", "client_response_ns": None,
                    "reference_only": native}
                if output in ("production_capture", "production_donor_capture"):
                    role = "donor" if output.endswith("donor_capture") else "recipient"
                    meta["metadata"] = {"handle": deepcopy(handles["production_" + role])}
                row["outputs"][output] = meta

        for stage in ("native_identity_1", "native_identity_2", "native_donor_capture", "native_donor_1", "native_donor_2"):
            event(None, None, None, output=stage)
        for arm in ("production", "retained"):
            event(arm, "capture", None, output=arm + "_capture")
            event(arm, "donor_capture", "captured", output=arm + "_donor_capture")
        for operation, phase in (("park", "parked"), ("restore", "restored")):
            for arm in ("production", "retained"):
                event(arm, operation, phase)
        for operation in ("identity", "donor", "identity_after"):
            for arm in ("production", "retained"):
                event(arm, operation, operation, output=arm + "_" + operation)
        for arm in ("production", "retained"):
            members = []
            inventory = [("donor", "hidden", [1, 1, 32], "torch.float32"),
                ("recipient", "hidden", [1, 7, 32], "torch.float32"),
                ("recipient", "attention_mask", [1, 1, 7, 7], "torch.float32"),
                ("recipient", "cache_position", [7], "torch.int64"),
                ("recipient", "position_ids", [1, 7], "torch.int64"),
                ("recipient", "position_embeddings.0", [1, 7, 8], "torch.float32"),
                ("recipient", "position_embeddings.1", [1, 7, 8], "torch.float32")]
            for number, (role, field, shape, dtype) in enumerate(inventory):
                paths = [role + ".hidden"] if field == "hidden" else [f"recipient.context.{i}.1.{field}" for i in range(cut, 40)]
                member = {"name": paths[0], "paths": paths, "owner": owner, "role": role,
                    "version": 0 if arm == "production" else None, "shape": shape, "dtype": dtype,
                    "bytes": math.prod(shape) * (8 if dtype == "torch.int64" else 4),
                    "content_sha256": digest([cut, role, field]), "device": "cpu", "pinned": False,
                    "residency": "resident", "storage_id": arm + "-storage-" + str(number)}
                if arm == "production":
                    member.update(state_id=case + "-state-" + str(number), active_borrows=0)
                members.append(member)
            records = [{"role": role, "owner": owner, "cut": cut - 1, "model_identity": digest(scope["model"]),
                "handle": handles[arm + "_" + role]["id"] if arm == "production" else handles[arm + "_" + role]}
                for role in ("recipient", "donor")]
            row["states"][arm] = {}
            size = sum(member["bytes"] for member in members)
            for phase in ("captured", "parked", "restored", "identity", "donor", "identity_after"):
                parked = phase == "parked"
                snapshot = {"owner": owner, "epoch": None, "epoch_scope": "not_exercised_by_closed_capture_protocol",
                    "physical_scope": "cpu_structural_only", "records": deepcopy(records), "members": deepcopy(members)}
                for member in snapshot["members"]:
                    member["residency"] = "parked" if parked else "resident"
                if arm == "production":
                    snapshot["store_stats"] = {"device": "cpu", "entries": 7, "sessions": 1,
                        "resident_states": 0 if parked else 7, "parked_states": 7 if parked else 0,
                        "resident_bytes": 0 if parked else size, "parked_bytes": size if parked else 0,
                        "pinned_parked_bytes": 0, "host_capacity_bytes": 16 * 1024**2,
                        "host_reserved_bytes": size if parked else 0, "max_host_reserved_bytes": 0 if phase == "captured" else size}
                else:
                    snapshot["immutable_host_images"] = 0 if phase == "captured" else 2
                    snapshot["authoritative_host_members"] = [] if phase == "captured" else [
                        {**deepcopy(member), "residency": "authoritative_host",
                         "storage_id": "separate-host-" + member["storage_id"]} for member in members]
                row["states"][arm][phase] = snapshot
        removed = case + "-state-1"
        row["missing_backing_fault"] = {"state_id": removed, "released": True}

        def control(name, message, exception):
            start = clock[0]
            clock[0] += 10
            row["controls"].append({"name": name, "owner": owner,
                "requested_owner": "foreign-" + owner if name == "foreign_owner" else owner,
                "handle": handles["production_recipient"]["id"], "request_handle": deepcopy(handles["production_recipient"]),
                "visits": [], "output_produced": False, "message": message, "error": message,
                "exception_type": exception, "start_ns": start, "end_ns": start + 2})
        control("foreign_owner", "CONTINUATION_REFUSED: foreign checkpoint", "ContinuationError")
        control("missing_backing", f"state {removed} not found", "StateNotFound")
        for arm in ("production", "retained"):
            event(arm, "close", "closed")
        control("stale_handle", "CONTINUATION_REFUSED: missing/released checkpoint", "ContinuationError")
        row["end_ns"] = clock[0]
        row["cleanup"] = {"owner": owner, "store_entries": 0, "records": 0, "retained_states": 0,
            "retained_host_images": 0, "observed_tensor_refs": 21, "live_tensor_refs": 0}
        report["rows"].append(row)
    return report, payload


class TestIndependentReducer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.payload = independent_fixture()
        result = reducer.reduce_report(cls.report, lambda meta: cls.payload[meta["tensor_file"]])
        if not result["qualified"]:
            raise AssertionError([item for item in result["checks"] if not item["passed"]])

    def mutated(self, fn, expected):
        report, payload = deepcopy(self.report), dict(self.payload)
        fn(report, payload)
        # Preserve an internally coherent scope identity. Policy mutations must
        # fail independent policy validation, not only a stale declared digest.
        report["scope_sha256"] = digest(report["scope"])
        result = reducer.reduce_report(report, lambda meta: payload[meta["tensor_file"]])
        self.assertFalse(result["qualified"])
        failures = {item["name"] for item in result["checks"] if not item["passed"]}
        self.assertIn(expected, failures, failures)

    def test_positive_complete_matrix_loads_all_75_tensors(self):
        seen = []
        def load(meta):
            seen.append(meta["tensor_file"])
            return self.payload[meta["tensor_file"]]
        result = reducer.reduce_report(self.report, load)
        self.assertTrue(result["qualified"])
        self.assertEqual(len(result["rows"]), 5)
        self.assertEqual(len(seen), 75)
        self.assertEqual(len(set(seen)), 75)
        for key in ("actual_model_qualified", "public_path_qualified", "physical_reclamation_qualified", "performance_comparison"):
            self.assertIs(result[key], False)
        self.assertFalse(torch.cuda.is_initialized())

    def test_matrix_identity_and_scope_mutations(self):
        cases = [
            ("missing_final_case", lambda r, p: r["rows"].pop(), "complete_case_matrix"),
            ("duplicate_final_case", lambda r, p: r["rows"].__setitem__(-1, deepcopy(r["rows"][-2])), "complete_case_matrix"),
            ("extra_case", lambda r, p: r["rows"].append(deepcopy(r["rows"][-1])), "complete_case_matrix"),
            ("off_by_one", lambda r, p: r["rows"][-1].__setitem__("cut_zero_based", 39), "row_04.identity"),
            ("different_row_model", lambda r, p: r["rows"][-1]["model_identity"].__setitem__("model_id", "other"), "row_04.identity"),
            ("unobserved_revision", lambda r, p: r["rows"][-1]["observed_model"].__setitem__("revision", "a"*40), "row_04.identity"),
            ("actual_promotion", lambda r, p: r.__setitem__("actual_model_qualified", True), "report_scope"),
            ("wire_promotion", lambda r, p: r.__setitem__("public_path_qualified", True), "report_scope"),
            ("physical_promotion", lambda r, p: r.__setitem__("physical_reclamation_qualified", True), "report_scope"),
            ("IDs_changed", lambda r, p: r["scope"]["inputs"]["recipient_ids"].__setitem__(-1, 12), "independent_geometry"),
            ("dtype_changed", lambda r, p: r["scope"]["execution"].__setitem__("parameter_dtype", "float16"), "independent_geometry"),
            ("tolerance_loosened", lambda r, p: r["scope"]["numerical"].__setitem__("atol", 10.0), "independent_geometry"),
            ("output_count_lowered", lambda r, p: r["scope"].__setitem__("expected_saved_output_count", 50), "independent_geometry"),
            ("resource_cap_raised", lambda r, p: r["scope"]["resources"].__setitem__("worker_host_limit_bytes", 8*1024**3), "independent_geometry"),
            ("host_budget_exceeded", lambda r, p: r["memory"].__setitem__("peak_rss_bytes", 4*1024**3+1), "resource_observations"),
            ("empty_memory_observation", lambda r, p: r["memory"].__setitem__("rss_bytes", 0), "resource_observations"),
        ]
        for name, mutation, check in cases:
            with self.subTest(name=name): self.mutated(mutation, check)

    def test_final_output_shape_dtype_visits_and_clock_mutations(self):
        stage = "production_identity_after"
        def metadata(r): return r["rows"][-1]["outputs"][stage]
        def change_tensor(fn):
            return lambda r, p: p.__setitem__(metadata(r)["tensor_file"], fn(p[metadata(r)["tensor_file"]]))
        output_check = "row_04.output_" + stage
        cases = [
            ("empty", change_tensor(lambda x: x[:, :0, :]), output_check),
            ("truncated", change_tensor(lambda x: x[:, -1:, :]), output_check),
            ("fp16", change_tensor(lambda x: x.half()), output_check),
            ("nonfinite", change_tensor(lambda x: x * float("nan")), output_check),
            ("altered_final_logits", change_tensor(lambda x: x + 1), "row_04.numerical"),
            ("last_head_missing", lambda r, p: metadata(r)["visits"].pop(), output_check),
            ("last_norm_missing", lambda r, p: metadata(r)["visits"].remove("final_norm"), output_check),
            ("tail_off_by_one", lambda r, p: metadata(r)["visits"].__setitem__(0, "block:38"), output_check),
            ("prefix_reexecuted", lambda r, p: metadata(r)["visits"].insert(0, "block:0"), output_check),
            ("wrong_input", lambda r, p: metadata(r).__setitem__("input_kind", "donor"), output_check),
            ("grad_enabled", lambda r, p: metadata(r).__setitem__("grad_enabled", True), output_check),
            ("reported_dtype", lambda r, p: metadata(r).__setitem__("dtype", "torch.float16"), output_check),
            ("reported_bytes", lambda r, p: metadata(r).__setitem__("bytes", 3583), output_check),
            ("inverted_clock", lambda r, p: metadata(r).__setitem__("cpu_materialized_ns", metadata(r)["start_ns"]), output_check),
            ("missing_stage", lambda r, p: r["rows"][-1]["outputs"].pop(stage), "row_04.output_coverage"),
        ]
        for name, mutation, check in cases:
            with self.subTest(name=name): self.mutated(mutation, check)

    def test_independent_oracle_and_intervention_mutations(self):
        def tensor_change(stage, fn):
            def change(r, p):
                key = r["rows"][-1]["outputs"][stage]["tensor_file"]
                p[key] = fn(p[key])
            return change
        def coherent_ineffective(r, p):
            outputs = r["rows"][-1]["outputs"]
            value = p[outputs["native_identity_1"]["tensor_file"]]
            for stage in ("native_donor_1", "native_donor_2", "production_donor", "retained_donor"):
                p[outputs[stage]["tensor_file"]] = value.clone()
        for name, fn in (
            ("identity_repeat_drift", tensor_change("native_identity_2", lambda x: x + 1e-7)),
            ("donor_repeat_drift", tensor_change("native_donor_2", lambda x: x + 1e-7)),
            ("retained_donor_wrong", tensor_change("retained_donor", lambda x: x + 1)),
            ("donor_capture_wrong", tensor_change("production_donor_capture", lambda x: x + 1)),
            ("coherent_ineffective_intervention", coherent_ineffective),
        ):
            with self.subTest(name=name): self.mutated(fn, "row_04.numerical")

    def test_state_and_cleanup_mutations(self):
        def row(r): return r["rows"][-1]
        def snapshot(r, phase="identity_after", arm="production"): return row(r)["states"][arm][phase]
        def member(r): return snapshot(r)["members"][0]
        cases = [
            ("owner", lambda r, p: member(r).__setitem__("owner", "foreign"), "immutable_backing"),
            ("role", lambda r, p: member(r).__setitem__("role", "recipient"), "immutable_backing"),
            ("version", lambda r, p: member(r).__setitem__("version", 2), "immutable_backing"),
            ("state_id", lambda r, p: member(r).__setitem__("state_id", "replacement"), "immutable_backing"),
            ("content_changed", lambda r, p: member(r).__setitem__("content_sha256", "f"*64), "immutable_backing"),
            ("hidden_shape", lambda r, p: member(r).__setitem__("shape", [1, 7, 32]), "immutable_backing"),
            ("member_bytes", lambda r, p: member(r).__setitem__("bytes", 127), "immutable_backing"),
            ("missing_parked_backing_ACK_survives", lambda r, p: snapshot(r, "parked")["members"].clear(), "immutable_backing"),
            ("no_transition", lambda r, p: snapshot(r, "parked")["members"][0].__setitem__("residency", "resident"), "immutable_backing"),
            ("context_path_missing", lambda r, p: snapshot(r)["members"][2]["paths"].clear(), "immutable_backing"),
            ("missing_snapshot", lambda r, p: row(r)["states"]["production"].pop("restored"), "immutable_backing"),
            ("host_cap_changed", lambda r, p: snapshot(r)["store_stats"].__setitem__("host_capacity_bytes", 1), "immutable_backing"),
            ("host_image_missing", lambda r, p: snapshot(r, arm="retained").__setitem__("immutable_host_images", 0), "immutable_backing"),
            ("retained_refs", lambda r, p: row(r)["cleanup"].__setitem__("live_tensor_refs", 1), "lifecycle_cleanup"),
            ("empty_weakref_inventory", lambda r, p: row(r)["cleanup"].__setitem__("observed_tensor_refs", 0), "lifecycle_cleanup"),
            ("store_not_closed", lambda r, p: row(r)["cleanup"].__setitem__("store_entries", 1), "lifecycle_cleanup"),
            ("wrong_close_owner", lambda r, p: row(r)["lifecycle"][-1].__setitem__("owner", "foreign"), "lifecycle_cleanup"),
            ("restore_called_after_resume", lambda r, p: row(r)["lifecycle"].__setitem__(6, deepcopy(row(r)["lifecycle"][8])), "lifecycle_cleanup"),
        ]
        for name, mutation, check in cases:
            with self.subTest(name=name): self.mutated(mutation, "row_04." + check)

    def test_refusal_controls_must_fail_for_intended_reason(self):
        def row(r): return r["rows"][-1]
        def control(r, index=2): return row(r)["controls"][index]
        cases = [
            ("missing_stale", lambda r, p: row(r)["controls"].pop()),
            ("wrong_handle", lambda r, p: control(r).__setitem__("handle", "unrelated")),
            ("malformed_wire_schema", lambda r, p: control(r)["request_handle"].__setitem__("schema", "other")),
            ("wrong_request_handle", lambda r, p: control(r)["request_handle"].__setitem__("id", "unrelated")),
            ("capture_handle_not_returned", lambda r, p: row(r)["outputs"]["production_capture"]["metadata"]["handle"].__setitem__("id", "unrelated")),
            ("forward_despite_refusal", lambda r, p: control(r)["visits"].append("block:39")),
            ("output_despite_refusal", lambda r, p: control(r).__setitem__("output_produced", True)),
            ("generic_exception", lambda r, p: control(r).__setitem__("exception_type", "ValueError")),
            ("malformed_instead_of_stale", lambda r, p: control(r).__setitem__("message", "CONTINUATION_REFUSED: malformed handle")),
            ("foreign_same_owner", lambda r, p: control(r, 0).__setitem__("requested_owner", row(r)["owner"])),
            ("fault_not_released", lambda r, p: row(r)["missing_backing_fault"].__setitem__("released", False)),
            ("fault_unrelated_state", lambda r, p: row(r)["missing_backing_fault"].__setitem__("state_id", "unrelated")),
            ("stale_before_close", lambda r, p: control(r).__setitem__("start_ns", row(r)["lifecycle"][-1]["start_ns"] - 1)),
            ("backing_only_after_close", lambda r, p: control(r, 1).__setitem__("end_ns", row(r)["lifecycle"][-1]["end_ns"] + 1)),
        ]
        for name, mutation in cases:
            with self.subTest(name=name): self.mutated(mutation, "row_04.refusal_controls")

    def test_separate_authoritative_host_image_mutations(self):
        def snapshot(r, phase="identity_after"):
            return r["rows"][-1]["states"]["retained"][phase]
        def member(r, phase="identity_after"):
            return snapshot(r, phase)["authoritative_host_members"][0]
        cases = [
            ("host_only_content_corruption_after_restore", lambda r, p: member(r).__setitem__("content_sha256", "f"*64)),
            ("host_only_owner_corruption", lambda r, p: member(r).__setitem__("owner", "foreign")),
            ("host_only_shape_corruption", lambda r, p: member(r).__setitem__("shape", [1, 7, 32])),
            ("host_only_image_removed", lambda r, p: snapshot(r)["authoritative_host_members"].clear()),
            ("host_storage_mislabeled_as_current", lambda r, p: member(r).__setitem__("residency", "resident")),
            ("host_backing_wrong_at_first_park", lambda r, p: member(r, "parked").__setitem__("content_sha256", "f"*64)),
            ("host_claimed_before_first_park", lambda r, p: snapshot(r, "captured")["authoritative_host_members"].append(deepcopy(member(r)))),
        ]
        for name, mutation in cases:
            with self.subTest(name=name): self.mutated(mutation, "row_04.retained_host_immutability")

    def test_geometry_arithmetic_is_independent_and_full_matrix(self):
        value = reducer.scope_geometry(independent_scope())
        self.assertEqual(value["full_outputs"], 75)
        self.assertEqual(value["output_bytes"], 3584)
        self.assertEqual(value["hidden_bytes"], 896)
        self.assertEqual(75 * 2048 * 32000 * 4, 19660800000)

    def test_reducer_does_not_import_acquisition_or_execution_helpers(self):
        import ast
        source = Path(reducer.__file__).read_text()
        imported = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import): imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom): imported.append(node.module or "")
        self.assertFalse(any(name.endswith((".protocol", ".acquire", ".adapters", ".reference", ".baseline"))
            or "continuation_executor" in name or "persistent_state_store" in name for name in imported), imported)


if __name__ == "__main__":
    unittest.main()
