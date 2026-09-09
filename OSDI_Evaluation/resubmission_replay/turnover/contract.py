"""Small fail-closed reduction for the bounded public A -> B -> A witness.

No runtime imports. Tensor loading is injected so CPU mutation tests exercise
the same reducer as a saved GPU capture, not a second validation loop.
"""
SCHEMA = "r9aa-turnover/1"
MODELS = {
    "A": {"name": "gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e"},
    "B": {"name": "distilgpt2", "revision": "2290a62682d06624634c1f46a6ad5be0f47f38aa"},
}
INPUT_IDS = [464, 717, 412, 6297, 286, 262, 2068, 318, 257, 3227, 13,
             198, 464, 717, 412, 6297, 286, 262, 2068, 318, 257, 3227, 13]

# Independent bounded inventories, not the number/names reported by Djinn.
# Both pinned config.json files specify n_positions=1024, n_embd=768;
# gpt2 has n_layer=12 and distilgpt2 n_layer=6. Transformers 4.44.2
# GPT2Attention.__init__ registers bias[1,1,1024,1024] (bool) and
# masked_bias[] (converted to FP16), both persistent=False, in every block.
# GPT2LMHeadModel/GPT2Model/GPT2Block declare the parameter names below.
# audit_reduction.py preserves those external config/source bytes and hashes.
LAYER_COUNTS = {"gpt2": 12, "distilgpt2": 6}


def expected_buffer_inventory(name):
    return {f"transformer.h.{i}.attn.{leaf}": {
                "name": f"transformer.h.{i}.attn.{leaf}",
                "shape": [1, 1, 1024, 1024] if leaf == "bias" else [],
                "bytes": 1024 ** 2 if leaf == "bias" else 2,
                "dtype": "torch.bool" if leaf == "bias" else "torch.float16",
                "persistent": False, "classification": "auxiliary_nonpersistent"}
            for i in range(LAYER_COUNTS[name]) for leaf in ("bias", "masked_bias")}


def expected_parameter_names(name):
    base = {"transformer.wte.weight", "transformer.wpe.weight", "transformer.ln_f.weight",
            "transformer.ln_f.bias", "lm_head.weight"}
    return base | {f"transformer.h.{i}.{module}.{leaf}" for i in range(LAYER_COUNTS[name])
                   for module in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj")
                   for leaf in ("weight", "bias")}


def _complete_inventory(value):
    buffers, parameters = value["buffers"], value["parameters"]
    expected = expected_buffer_inventory(value["name"])
    actual_names = [b["name"] for b in buffers]
    parameter_names = [p["name"] for p in parameters]
    return (len(actual_names) == len(set(actual_names)) and set(actual_names) == set(expected)
            and len(parameter_names) == len(set(parameter_names))
            and set(parameter_names) == expected_parameter_names(value["name"])
            and all(all(b[k] == target for k, target in expected[b["name"]].items()) for b in buffers))


def _wire_error_consistent(control):
    decoded, normalized = control["decoded_wire_response"], control["response"]
    # These are the frozen ordinary wire enum values, not a substring match.
    if decoded["message_type"] == 0xFF:  # MessageType.ERROR / SecureSerializer
        actual = decoded["response"]
        return normalized == actual and actual.get("status") == "error" and actual.get("result") is None
    if decoded["message_type"] == 0x06:  # MessageType.EXECUTE_MODEL / binary result
        return (decoded["status"] == "error" and decoded["result"] is None
                and normalized == {"status": decoded["status"], "code": decoded["metrics"].get("error_code"),
                                   "message": decoded["message"]})
    return False


def protocol():
    return {
        "schema": SCHEMA, "models": MODELS, "sequence": ["A", "B", "A"],
        "input_ids": INPUT_IDS, "dtype": "float16", "attention": "eager",
        "ring_capacity_bytes": int(.32 * 1024 ** 3), "max_absolute_logit_error": 0.0,
        "budget_kind": "controlled_ring_not_physical_device_oversubscription",
        "comparison": False,
        "worker_environment": {
            "DJINN_ENABLE_RING_TURNOVER": "1",
            "DJINN_RING_TURNOVER_ALLOWED_MODELS": "gpt2,distilgpt2",
            "GENIE_VMU_RING_THRESHOLD": "0", "GENIE_VMU_RING_BUFFER_GB": "0.32",
            "DJINN_RING_REQUIRE_VMU": "1", "DJINN_RING_STREAMING_SLOTS": "2",
            "DJINN_RING_SLOT_SIZING": "exact", "DJINN_RING_RESIDENT_ALIASES": "separate",
            "DJINN_RING_RESIDENCY_POLICY": "registration",
            "DJINN_SESSION_LEASE_TIMEOUT_SECONDS": "7200",
            "DJINN_MODEL_REGISTRATION_TIMEOUT_S": "1200",
        },
    }


def _interval(value):
    return (isinstance(value, dict) and set(value) >= {"start_ns", "end_ns"}
            and type(value["start_ns"]) is int and type(value["end_ns"]) is int
            and 0 < value["start_ns"] < value["end_ns"])


def _closed(value):
    return isinstance(value, dict) and value.get("status") == "success"


def _model(observation, fingerprint):
    return observation["models"][fingerprint]


def _binding_signature(observation, fingerprint):
    value = _model(observation, fingerprint)
    return [(p["name"], p["device"], p["storage"], p["pointer"], p["bytes"])
            for p in value["parameters"] + value["buffers"]]


def _resident(observation, fingerprint, identity, capacity):
    value = _model(observation, fingerprint)
    parameters = value["parameters"]
    buffers = value["buffers"]
    registration = observation["registrations"][fingerprint]
    intervals = registration["allocation_intervals"]
    geometry = (bool(intervals) and all(type(a) is int and type(b) is int and 0 <= a < b <= capacity
                for a, b in intervals)
                and all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))
                and intervals[0][0] == registration["allocation_start"]
                and intervals[-1][1] == registration["allocation_end"]
                and registration["aligned_footprint_bytes"] == registration["allocation_end"] - registration["allocation_start"]
                and sum(b - a for a, b in intervals) == registration["allocation_payload_bytes"]
                and len(intervals) == registration["allocation_count"] and registration["streaming_slot_count"] == 0)
    return (observation["cached_fingerprints"] == [fingerprint]
            and list(observation["registrations"]) == [fingerprint]
            and observation["ring_capacity_bytes"] == capacity
            and value["name"] == identity["name"] and value["revision"] == identity["revision"]
            and value["dtype"] == "torch.float16" and value["attention"] == "eager"
            and bool(parameters) and all(p["device"] == "cuda:0" and p["ring_bound"] for p in parameters)
            and all(b["device"] == "cuda:0" and (not b["persistent"] or b["ring_bound"]) for b in buffers)
            and registration["streamed_bytes"] == 0 and geometry and _complete_inventory(value)
            and 0 < registration["aligned_footprint_bytes"] <= capacity)


def _retired(observation, fingerprint):
    value = _model(observation, fingerprint)
    parameters = value["parameters"]
    buffers = value["buffers"]
    return (observation["cached_fingerprints"] == [] and observation["registrations"] == {}
            and bool(parameters) and _complete_inventory(value)
            and all(p["device"] == "cpu" and not p["ring_bound"] for p in parameters + buffers))


def reduce_capture(report, native, frozen, load_tensor):
    """Return every failed obligation; malformed/missing evidence never passes.

    ``native`` is a separately acquired ordinary-HF reference, not values
    extracted from any Djinn output. Full tensor equality is predeclared here;
    token equality alone and producer-provided equality flags are insufficient.
    """
    import torch
    checks = {}
    errors = {}

    def check(name, fn):
        try:
            checks[name] = bool(fn())
        except Exception as exc:
            checks[name] = False
            errors[name] = type(exc).__name__ + ": " + str(exc)

    def equal(left, right):
        return (torch.is_tensor(left) and torch.is_tensor(right) and left.numel() > 0
                and left.shape == right.shape and left.dtype == right.dtype
                and bool(torch.isfinite(left).all()) and bool(torch.isfinite(right).all())
                and torch.equal(left, right))

    check("protocol", lambda: frozen == protocol())
    check("acquisition_complete", lambda: report["schema"] == SCHEMA and report["completed"] is True)
    check("source_stable", lambda: report["source_unchanged"] is True)
    check("gpu_free_client", lambda: report["client_visible_gpus"] == 0
          and report["client_cuda_initialized"] is False)
    check("native_identity", lambda: native["models"] == frozen["models"]
          and native["input_ids"] == frozen["input_ids"]
          and native["dtype"] == frozen["dtype"] and native["attention"] == frozen["attention"])
    for key in MODELS:
        check("native_repeat_" + key, lambda key=key:
              equal(load_tensor(native["outputs"][key]), load_tensor(native["repeats"][key])))
    check("model_selection_sensitive", lambda:
          not equal(load_tensor(native["outputs"]["A"]), load_tensor(native["outputs"]["B"])))
    check("sequence", lambda: [(r["label"], r["model"]) for r in report["executions"]]
          == [("A1", "A"), ("B", "B"), ("A2", "A")])
    check("forward_count", lambda: report["final"]["forward_count"] == 4)

    for index, (label, key) in enumerate((("A1", "A"), ("B", "B"), ("A2", "A"))):
        def row(index=index):
            return report["executions"][index]
        check("output_" + label, lambda row=row, key=key:
              equal(load_tensor(row()["output"]), load_tensor(native["outputs"][key])))
        check("resident_binding_" + label, lambda row=row, key=key:
              _resident(row()["after"], row()["fingerprint"], MODELS[key], frozen["ring_capacity_bytes"]))
        check("execution_interval_" + label, lambda row=row: _interval(row()["interval"])
              and row()["after"]["forward_count"] == row()["before"]["forward_count"] + 1)
        check("close_" + label, lambda row=row: _closed(row()["close"]))

    def switches():
        return report["switches"]

    check("switch_sequence", lambda: [(r["label"], r["action"]) for r in switches()]
          == [("retire_A1", "retire"), ("retire_B", "retire"),
              ("reactivate_A", "reactivate"), ("retire_A2", "retire")])
    for index, label in enumerate(("retire_A1", "retire_B", "reactivate_A", "retire_A2")):
        def switch(index=index):
            return switches()[index]
        check("wire_receipt_" + label, lambda switch=switch:
              switch()["response"]["status"] == "success"
              and switch()["response"]["action"] == switch()["action"]
              and switch()["response"]["fingerprint"] == switch()["fingerprint"]
              and isinstance(switch()["response"]["turnover"], dict)
              and bool(switch()["response"]["turnover"]))
        check("switch_interval_" + label, lambda switch=switch: _interval(switch()["interval"])
              and switch()["after"]["forward_count"] == switch()["before"]["forward_count"])
        if label != "reactivate_A":
            check("physical_detachment_" + label, lambda switch=switch:
                  _retired(switch()["after"], switch()["fingerprint"]))
            check("retirement_moved_bytes_" + label, lambda switch=switch:
                  switch()["after"]["d2h_ring_bytes"] > switch()["before"]["d2h_ring_bytes"]
                  and switch()["after"]["d2h_copy_count"] > switch()["before"]["d2h_copy_count"])
        else:
            check("reactivated_old_host_module", lambda switch=switch:
                  _model(switch()["before"], switch()["fingerprint"])["instance"]
                  == _model(switch()["after"], switch()["fingerprint"])["instance"]
                  and _retired(switch()["before"], switch()["fingerprint"])
                  and _resident(switch()["after"], switch()["fingerprint"], MODELS["A"],
                                frozen["ring_capacity_bytes"]))
            check("reactivation_moved_bytes", lambda switch=switch:
                  switch()["after"]["h2d_ring_bytes"] > switch()["before"]["h2d_ring_bytes"]
                  and switch()["after"]["copy_count"] > switch()["before"]["copy_count"])

    def live():
        return report["controls"]["live_state"]

    check("live_state_refused", lambda: live()["response"]["status"] == "error"
          and live()["response"]["code"] == "RING_TURNOVER_BUSY"
          and live()["before"]["live_state_entries"] > 0
          and _interval(live()["interval"]) and _closed(live()["close"]))
    check("live_state_no_mutation", lambda: live()["before"]["registrations"] == live()["after"]["registrations"]
          and live()["before"]["cached_fingerprints"] == live()["after"]["cached_fingerprints"]
          and _binding_signature(live()["before"], live()["fingerprint"])
              == _binding_signature(live()["after"], live()["fingerprint"])
          and live()["before"]["forward_count"] == live()["after"]["forward_count"])

    def stale():
        return report["controls"]["stale_model"]

    check("stale_wire_refused", lambda: stale()["response"]["status"] == "error"
          and stale()["response"]["code"] == "RING_MODEL_RETIRED" and _interval(stale()["interval"]))
    check("stale_decoded_wire_consistent", lambda: _wire_error_consistent(stale()))
    check("stale_close_success", lambda: _closed(stale()["close"]))
    check("stale_no_execution", lambda:
          stale()["before"]["forward_count"] == stale()["after"]["forward_count"]
          and stale()["before"]["registrations"] == stale()["after"]["registrations"])
    check("individual_fit_aggregate_pressure", lambda:
          report["executions"][0]["after"]["registrations"][report["executions"][0]["fingerprint"]]["aligned_footprint_bytes"]
          + report["executions"][1]["after"]["registrations"][report["executions"][1]["fingerprint"]]["aligned_footprint_bytes"]
          > frozen["ring_capacity_bytes"])
    check("one_load_each", lambda: [(r["name"], r["revision"]) for r in report["final"]["loads"]]
          == [(MODELS[k]["name"], MODELS[k]["revision"]) for k in ("A", "B")])
    check("registration_intervals", lambda: [r["model"] for r in report["registrations"]] == ["A", "B"]
          and all(_interval(r["interval"]) and r["after"]["h2d_ring_bytes"] > r["before"]["h2d_ring_bytes"]
                  for r in report["registrations"]))
    check("all_copies_recorded", lambda: report["final"]["copy_count"] == len(report["copies"])
          and all(type(c["bytes"]) is int and c["bytes"] > 0 for c in report["copies"])
          and sum(c["bytes"] for c in report["copies"]) == report["final"]["h2d_ring_bytes"])
    check("all_d2h_copies_recorded", lambda: report["final"]["d2h_copy_count"] == len(report["d2h_copies"])
          and all(type(c["bytes"]) is int and c["bytes"] > 0 for c in report["d2h_copies"])
          and sum(c["bytes"] for c in report["d2h_copies"]) == report["final"]["d2h_ring_bytes"])

    def observations():
        rows = [report["initial"], report["final"]]
        for key in ("executions", "switches", "registrations"):
            for item in report[key]:
                rows.extend((item["before"], item["after"]))
        for item in report["controls"].values():
            rows.extend((item["before"], item["after"]))
        return rows

    check("same_worker_and_ring", lambda: len({(o["worker_pid"], o["worker_start_ticks"])
          for o in observations()}) == 1 and len({o["ring_storage"] for o in observations()
          if o["ring_storage"] is not None}) == 1)
    check("final_cleanup", lambda: report["final"]["cached_fingerprints"] == []
          and report["final"]["registrations"] == {} and report["final"]["live_state_entries"] == 0)
    check("final_retained_models_detached", lambda:
          set(report["final"]["models"]) == {report["executions"][0]["fingerprint"], report["executions"][1]["fingerprint"]}
          and all(_retired(report["final"], report["executions"][i]["fingerprint"])
                  and _model(report["final"], report["executions"][i]["fingerprint"])["name"] == MODELS[key]["name"]
                  and _model(report["final"], report["executions"][i]["fingerprint"])["revision"] == MODELS[key]["revision"]
                  for i, key in ((0, "A"), (1, "B"))))
    return {"schema": "r9aa-turnover-reduction/2", "checks": checks, "errors": errors,
            "qualified": bool(checks) and all(checks.values()),
            "pass_count": sum(checks.values()), "fail_count": sum(not v for v in checks.values()),
            "comparison": False, "physical_device_oversubscription": False,
            "scope": "explicit quiescent controlled-ring A->B->A full-forward correctness only"}
