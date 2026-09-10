"""Independent CPU mutations of complete evidence; no acquisition claims."""
import copy
import json
import math
import struct
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from . import reduce as r
from . import service
from .test_protocol import scope_fixture
from OSDI_Evaluation.resubmission_replay.actual_roster.test_reduce import public_inventory, memory


def plan_artifact(capacity, owners, *, fail=False, consume=True):
    from djinn.server.meta_simulator import MetaSimulator, MemoryEstimationError
    probe = service.PlanCacheProbe(capacity)
    model = torch.nn.Linear(2, 4)
    inputs = {name: torch.zeros(1, 128, dtype=torch.long)
              for name in ("input_ids", "attention_mask", "position_ids")}
    with probe.installed(MetaSimulator):
        simulator = MetaSimulator()
        for index, owner in enumerate(owners):
            probe.owner = owner
            if fail:
                with patch.object(simulator, "_plan_allocations", side_effect=RuntimeError("test failure")):
                    with pytest.raises(MemoryEstimationError):
                        simulator.get_plan(model, inputs, None)
            else:
                plan = simulator.get_plan(model, inputs, None)
                if consume:
                    probe.consume(index, SimpleNamespace(plan_summary=plan.semantic_summary))
    return probe.artifact()


def gpt2_observation(spec, *, resident=True, cold=False):
    """Config-sized metadata, including distinct named allocations/tied bindings."""
    identity = spec["models"]["gpt2"]
    fp, instance, base, start = "fp-gpt2", 1, 1000000, 16
    shapes = [("transformer.wte.weight", [50257, 768]), ("transformer.wpe.weight", [1024, 768])]
    for i in range(12):
        for name, shape in (("ln_1", [768]), ("attn.c_attn", [768, 2304]),
                            ("attn.c_proj", [768, 768]), ("ln_2", [768]),
                            ("mlp.c_fc", [768, 3072]), ("mlp.c_proj", [3072, 768])):
            shapes.extend([(f"transformer.h.{i}.{name}.weight", shape),
                           (f"transformer.h.{i}.{name}.bias", [shape[-1]])])
    shapes.extend([("transformer.ln_f.weight", [768]), ("transformer.ln_f.bias", [768]),
                   ("lm_head.weight", [50257, 768])])
    params, spans, offset = [], [], start
    for i, (name, shape) in enumerate(shapes):
        size = 2 * math.prod(shape)
        params.append(dict(name=name, shape=shape, bytes=size, dtype="torch.float16", ring_bound=resident,
            device="cuda:0" if resident else "cpu", pinned=not resident,
            storage=123 if resident else 1000+i, storage_bytes=spec["ring_capacity_bytes"] if resident else size,
            pointer=base+offset if resident else base+i*16))
        spans.append([offset, offset+size])
        offset += size
    # Full-resident binding visits lm_head last; retirement deduplicates the
    # common object on the first wte visit and preserves the tied CPU authority.
    target, source = (params[0], params[-1]) if resident else (params[-1], params[0])
    target.update({k: source[k] for k in ("storage", "pointer", "storage_bytes")})
    row = dict(name=identity["model_id"], revision=identity["revision"], instance=instance,
        attention="eager", retired_marker=not resident, parameters=params,
        buffers=[dict(value, device="cuda:0" if resident and not cold else "cpu")
                 for value in r.p.old_switch.expected_buffer_inventory("A").values()])
    ob = dict(models={fp: row}, registrations={}, cached_fingerprints=[fp] if resident else [],
        retired_fingerprints=[] if resident else [fp], ring_capacity_bytes=spec["ring_capacity_bytes"],
        text_capacity_bytes=spec["text_capacity_bytes"], ring_backing="vmu_text_tail", ring_base_pointer=base,
        ring_storage=123, memory=memory(), **memory(), kv_sessions=[], live_state_entries=0, sessions={})
    if resident:
        ob["registrations"][fp] = dict(allocation_start=start, allocation_end=offset,
            resident_bytes=offset-start, aligned_footprint_bytes=offset-start,
            streamed_bytes=0, streaming_slot_count=0, allocation_intervals=spans)
    return ob


def raw_fixture(tmp_path, *, model="llama7b"):
    spec = scope_fixture(tmp_path, model=model)
    key, identity = spec["model"], spec["models"][spec["model"]]
    owner = r.p.owner(spec, 0)
    fp, instance = "fp-"+model, 1
    loads = [dict(name=identity["model_id"], revision=identity["revision"], instance=instance, start_ns=2, end_ns=5)]
    def observation(*, resident, count, clock, cold=False, initial=False):
        if model == "gpt2":
            ob = gpt2_observation(spec, resident=resident, cold=cold)
        else:
            ob, _, _ = public_inventory({**spec, "models": {key: identity}}, [key] if resident else [])
        ob["models"] = {} if initial else ob["models"]
        ob["retired_fingerprints"] = [] if resident or initial else [fp]
        if cold:
            for row in ob["models"][fp]["buffers"]:
                row["device"] = "cpu"
        ob.update(worker_pid=123, worker_start_ticks=456, monotonic_ns=clock, forward_count=count,
            loads=[] if initial else loads,
            sessions={} if count == 0 else {owner: dict(state="cleaned", reference_count={}, refs=0, cleanup_in_progress=False)})
        return ob
    shape = [1, 128, identity["config"]["vocab_size"]]
    value = torch.ones(shape, dtype=getattr(torch, identity["output_dtype"].removeprefix("torch.")))
    geometry = r.cache_geometry(identity)
    def request(ordinal=0, phase="qualification"):
        base = 100 + ordinal * 100
        return dict(ordinal=ordinal, phase=phase, owner=r.p.owner(spec, ordinal), model=key,
            revision=identity["revision"], contract_sha256=spec["contract_sha256"],
            input_ids=identity["forward_input_ids"], generated_tokens=0, request_start_ns=base,
            input_issued_ns=base+10, forward_issued_ns=base+20, output_received_ns=base+50, close_start_ns=base+51,
            close_end_ns=base+55, service_cycle_end_ns=base+55, capture_start_ns=base+56,
            capture_end_ns=base+60, logits_file=f"out{ordinal}.pt", logits_shape=shape, logits_dtype=identity["output_dtype"],
            close_success=True, input_h2d_bytes=3072, output_d2h_bytes=value.numel()*value.element_size(),
            input_event_ms=0.000001, forward_event_ms=0.000001, materialize_event_ms=0.000001,
            request_tensors_alive_after_close={"input": False, "output": False}, **geometry)
    def report(role, requests):
        return dict(schema="r9aj-p128-result/1", role=role, model=key, mode="instrumented", completed=True,
            contract_sha256=spec["contract_sha256"], requests=requests, episode_start_ns=1, setup_start_ns=2,
            setup_end_ns=6, block_end_ns=500, episode_end_ns=600, model_released_after_block=True,
            final_memory=memory(), defaults=dict(effective_use_cache=True, effective_return_dict=True),
            model_identity=dict(model_id=identity["model_id"], revision=identity["revision"], attention="eager",
                training=False, parameter_dtypes=["torch.float16"], parameter_devices=["cuda:0"]))
    reference = report("reference", [request(i, "oracle") for i in range(2)])
    native = report("native", [request()])
    public = report("public", [request()])
    row = public["requests"][0]
    metrics = dict(session_id=owner)
    close = dict(status="success", session_id=owner, closed=dict(kv_bytes=geometry["kv_tensor_bytes"],
                 persistent_states=0, pending_refs=0, pending_executions_cancelled=0))
    row.update(metrics=metrics, returned_session_id=owner, close=close,
        hints=dict(use_generate=False, session_id=owner, execution_phase="llm_prefill"),
        complete_decoded_response=dict(message_type=6, status="success", message=None, metrics=metrics,
            result=dict(tensor_file="out0.pt", shape=shape, dtype=identity["output_dtype"])),
        decoded_public_full_value_equality=True, reply_slot=dict(received=1, consumed=1, pending=0, peak_pending=1),
        client_memory=memory(), after=observation(resident=True, count=1, clock=170))
    public.update(fingerprint=fp, client_visible_gpus=0, client_cuda_initialized=False, client_memory=memory(),
        reply_slot=dict(received=1, consumed=1, pending=0, peak_pending=1),
        initial=observation(resident=False, count=0, clock=1, initial=True),
        registered=observation(resident=True, count=0, clock=7, cold=True),
        final=observation(resident=False, count=1, clock=590), retirement_start_ns=510,
        retirement=dict(message_type=5, response=dict(status="success"), end_ns=580))
    if model == "gpt2":
        public["retirement"]["response"]["turnover"] = dict(tensor_names=173, unique_tensor_objects=172,
            resident_d2h_bytes=identity["expected_weight_bytes"], auxiliary_d2h_bytes=identity["expected_aux_bytes"],
            reusable_ring_bytes=identity["expected_ring_bytes"], host_detached=True, retired=True,
            device_synchronized=True,
            host_retained_unique_storage_bytes=identity["expected_weight_bytes"]+identity["expected_aux_bytes"])
    event = dict(owner=owner, name=identity["model_id"], revision=identity["revision"], instance=instance,
        model=key, mode="instrumented", contract_sha256=spec["contract_sha256"], forward_count=1, success=True,
        start_ns=105, forward_start_ns=110, forward_end_ns=120, end_ns=145,
        effective_use_cache=True, effective_return_dict=True, prior_kv_present=False, generation_params_present=False,
        input_keys=["attention_mask", "input_ids", "position_ids"],
        input_shapes=dict.fromkeys(("input_ids", "attention_mask", "position_ids"), [1, 128]),
        logits_shape=shape, logits_dtype=identity["output_dtype"], input_value_reads=True,
        input_move_start_ns=109, input_move_end_ns=110, materialize_start_ns=121, materialize_end_ns=130,
        input_h2d_bytes=3072, output_d2h_bytes=value.numel()*value.element_size(),
        materializer_logit_source_device="cuda:0", materializer_logit_target_device="cpu",
        materialized_cache=geometry, input_event_ms=0.000001, forward_event_ms=0.000001, materialize_event_ms=0.000001,
        kwargs={k: r.p.contract(identity)[k] for k in ("input_ids", "attention_mask", "position_ids")}, **geometry)
    worker = dict(loads=loads, forwards=[dict(owner=owner, name=identity["model_id"], instance=instance, success=True,
        diagnostic_copy_observer=True, diagnostic_method_identity=dict(to_is_original=False, copy_is_original=False,
            to_is_observer=True, copy_is_observer=True))],
        lifecycle=[dict(action="retire", fingerprint=fp, success=True, start_ns=520, end_ns=570)])
    observed = dict(forwards=[event], cache=plan_artifact(1000, [owner]))
    observed["cache"]["calls"][0].update(start_ns=106, end_ns=109)
    observed["cache"]["estimates"][0].update(start_ns=107, end_ns=108)
    return spec, reference, native, public, worker, observed, value


def test_complete_control_fixture_passes_independent_reader(tmp_path):
    *records, value = raw_fixture(tmp_path)
    result = r.audit(*records, lambda role, name: value)
    assert result["qualified"], result["checks"]
    assert result["cache"]["hits"] == 0 and result["cache"]["benefit_claim"] is False


def test_gpt2_tied_control_and_unique_retirement_receipt(tmp_path):
    spec, reference, native, public, worker, observed, value = raw_fixture(tmp_path, model="gpt2")
    result = r.audit(spec, reference, native, public, worker, observed, lambda role, name: value)
    assert result["qualified"], result["checks"]
    public["retirement"]["response"]["turnover"]["resident_d2h_bytes"] = spec["models"]["gpt2"]["expected_ring_bytes"]
    result = r.audit(spec, reference, native, public, worker, observed, lambda role, name: value)
    assert not result["qualified"]


@pytest.mark.parametrize("resident,cold", [(True, True), (True, False), (False, False)])
def test_gpt2_exact_tied_allocated_live_and_retired_geometry(tmp_path, resident, cold):
    spec = scope_fixture(tmp_path)
    r.gpt2_inventory(gpt2_observation(spec, resident=resident, cold=cold), spec, "fp-gpt2", 1,
                     resident=resident, cold=cold)


@pytest.mark.parametrize("fault", ["untied", "foreign_alias", "partial_overlap", "missing_allocation",
    "duplicate_allocation", "unexpected_gap", "wrong_tied_slot", "wrong_unique_bytes", "host_alias", "host_ring"])
def test_gpt2_alias_or_allocation_mutations_refuse(tmp_path, fault):
    spec = scope_fixture(tmp_path)
    resident = not fault.startswith("host_")
    ob = gpt2_observation(spec, resident=resident)
    params = {item["name"]: item for item in ob["models"]["fp-gpt2"]["parameters"]}
    first, head = params["transformer.wte.weight"], params["lm_head.weight"]
    a, b = params["transformer.h.0.ln_1.weight"], params["transformer.h.0.ln_1.bias"]
    if fault == "untied": first["pointer"] = ob["ring_base_pointer"]+16
    elif fault == "foreign_alias": b["pointer"] = a["pointer"]
    elif fault == "partial_overlap": b["pointer"] = a["pointer"]+16
    elif fault == "missing_allocation": ob["registrations"]["fp-gpt2"]["allocation_intervals"].pop(0)
    elif fault == "duplicate_allocation":
        spans = ob["registrations"]["fp-gpt2"]["allocation_intervals"]
        spans[1] = spans[0][:]
    elif fault == "unexpected_gap": ob["registrations"]["fp-gpt2"]["allocation_intervals"][1][0] += 16
    elif fault == "wrong_tied_slot": first["pointer"] = head["pointer"] = ob["ring_base_pointer"]+16
    elif fault == "wrong_unique_bytes": spec["models"]["gpt2"]["expected_weight_bytes"] += 16
    elif fault == "host_alias": b.update({k: a[k] for k in ("storage", "pointer")})
    elif fault == "host_ring": first["storage"] = ob["ring_storage"]
    with pytest.raises(ValueError):
        r.gpt2_inventory(ob, spec, "fp-gpt2", 1, resident=resident)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "phase", "owner", "revision", "shape", "close",
    "mask", "position", "defaults", "prior_kv", "extra_forward", "mode", "live_kv", "copy_mode", "client_memory",
    "source_contract", "capture_in_timer", "retire_early", "plan_interval", "native_event"])
def test_record_mutations_fail(tmp_path, fault):
    spec, reference, native, public, worker, observed, value = raw_fixture(tmp_path)
    row, event = public["requests"][0], observed["forwards"][0]
    if fault == "missing": public["requests"].clear()
    elif fault == "duplicate": public["requests"].append(copy.deepcopy(row))
    elif fault == "phase": row["phase"] = "measured"
    elif fault == "owner": row["owner"] = "foreign"
    elif fault == "revision": row["revision"] = "f" * 40
    elif fault == "shape": row["logits_shape"] = [1, 1, 32000]
    elif fault == "close": row["close"]["status"] = "error"
    elif fault == "mask": event["kwargs"]["attention_mask"][0][30] = 0
    elif fault == "position": event["kwargs"]["position_ids"][0][-1] = 99
    elif fault == "defaults": event["effective_use_cache"] = False
    elif fault == "prior_kv": event["prior_kv_present"] = True
    elif fault == "extra_forward": event["forward_count"] = 2
    elif fault == "mode": event["input_value_reads"] = False
    elif fault == "live_kv": row["after"]["kv_sessions"] = ["foreign"]
    elif fault == "copy_mode": worker["forwards"][0]["diagnostic_method_identity"]["to_is_original"] = True
    elif fault == "client_memory": row["client_memory"]["peak_rss_bytes"] = None
    elif fault == "source_contract": row["contract_sha256"] = "c" * 64
    elif fault == "capture_in_timer": row["capture_start_ns"] = row["request_start_ns"]
    elif fault == "retire_early": worker["lifecycle"][0]["start_ns"] = 1
    elif fault == "plan_interval": observed["cache"]["calls"][0]["start_ns"] = 1
    elif fault == "native_event": native["requests"][0]["forward_event_ms"] = float("nan")
    result = r.audit(spec, reference, native, public, worker, observed, lambda role, name: value)
    assert not result["qualified"], fault


@pytest.mark.parametrize("model,dtype", [("gpt2", torch.float16), ("phi2", torch.float32), ("llama7b", torch.float32)])
def test_model_specific_full_raw_output_mutations(tmp_path, model, dtype):
    spec = scope_fixture(tmp_path, model=model)
    identity = spec["models"][model]
    value = torch.zeros(1, 128, identity["config"]["vocab_size"], dtype=dtype)
    r.equal(value, value, identity)
    changed = value.clone()
    changed[0, 0, -1] = 1  # Neither last-position nor argmax-only checking suffices.
    with pytest.raises(ValueError, match="full output"):
        r.equal(value, changed, identity)
    with pytest.raises(ValueError, match="model-specific"):
        r.equal(value, value[:, -1:], identity)
    with pytest.raises(ValueError, match="model-specific"):
        r.equal(value, value.double(), identity)


def test_cache_counter_and_successful_invocation_control():
    owners = ["one", "two", "three"]
    default, disabled = plan_artifact(1000, owners), plan_artifact(0, owners)
    result = r.cache_ablation(default, disabled)
    assert result["qualified"] and result["avoided_successful_estimates"] == 2
    changed = copy.deepcopy(default)
    changed["calls"][-1]["estimate_end"] += 1
    with pytest.raises(ValueError, match="invocation distinction"):
        r.audit_cache(changed, owners)
    with pytest.raises(ValueError, match="capacities"):
        r.cache_ablation(default, default)
    unconsumed = plan_artifact(1000, owners, consume=False)
    assert not r.cache_ablation(unconsumed, disabled)["qualified"]
    failures = plan_artifact(1000, owners, fail=True)
    assert not r.audit_cache(failures, owners)["cache_hit_qualified"]


def test_missing_guard_and_cross_contract_scope_refuse(tmp_path):
    spec = scope_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        r.guard_check(tmp_path / "missing.json", tmp_path, spec, "public")
    changed = scope_fixture(tmp_path, model="phi2")
    with pytest.raises(ValueError, match="scope drift"):
        r.compatible(spec, changed)
    changed = scope_fixture(tmp_path, mode="lean", stage="pilot")
    r.compatible(spec, changed)


def wire_fixture(value, metrics):
    metadata = json.dumps(dict(status="success", metrics=metrics, result_structure=None)).encode()
    shape, dtype = json.dumps(list(value.shape)).encode(), str(value.dtype).encode()
    raw = value.numpy().tobytes()
    return b"".join((bytes([2]), struct.pack(">I", len(metadata)), bytes([1]), metadata,
        struct.pack(">I", len(shape)), shape, struct.pack(">I", len(dtype)), dtype,
        struct.pack(">Q", len(raw)), raw))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_independent_complete_wire_decode_detects_same_length_mutation(tmp_path, dtype):
    identity = dict(config=dict(vocab_size=4), output_dtype=str(dtype))
    value = torch.zeros(1, 128, 4, dtype=dtype)
    payload = wire_fixture(value, dict(session_id="owner"))
    path = tmp_path / "reply.wire"
    path.write_bytes(payload)
    decoded, metadata = r.decode_wire(path, identity)
    r.equal(decoded, value, identity)
    assert metadata["metrics"] == dict(session_id="owner")
    mutated = bytearray(payload)
    mutated[-2] = 1
    path.write_bytes(mutated)
    changed, _ = r.decode_wire(path, identity)
    with pytest.raises(ValueError, match="full output"):
        r.equal(changed, value, identity)
    path.write_bytes(payload + b"extra")
    with pytest.raises(ValueError, match="trailing"):
        r.decode_wire(path, identity)
    path.write_bytes(payload[:-1])
    with pytest.raises(ValueError, match="truncated"):
        r.decode_wire(path, identity)


def copy_fixture(tmp_path, *, setup_bytes=16, retirement_bytes=12):
    spec = dict(model="gpt2", mode="instrumented", models=dict(gpt2=dict(
        expected_ring_bytes=16, expected_weight_bytes=12, expected_aux_bytes=4)))
    events = [dict(role=role, direction=direction, bytes=size, operation="Tensor.to",
        source_device="cpu" if direction == "h2d" else "cuda:0",
        target_device="cuda:0" if direction == "h2d" else "cpu", start_ns=start, end_ns=start+1,
        completion="test-only API issuance") for role, direction, size, start in
        (("weight", "h2d", setup_bytes, 11), ("buffer", "h2d", 4, 21),
         ("weight", "d2h", retirement_bytes, 31), ("buffer", "d2h", 4, 33))]
    encoder, decoder = r.ledger.Encoder(), r.ledger.Decoder()
    def observation(count, clock):
        selected = events[:count]
        raw = dict(worker_pid=123, worker_start_ticks=456, monotonic_ns=clock, copy_count=count,
            copy_events=selected, copy_totals={key: sum(e["bytes"] for e in selected
                if key == e["role"]+"_"+e["direction"]+"_bytes") for key in r.ledger.TOTAL_KEYS})
        return decoder.snapshot(encoder.snapshot(raw))
    report = dict(initial=observation(0, 1), registered=observation(1, 15),
        requests=[dict(after=observation(2, 25), request_start_ns=20, output_received_ns=24)],
        final=observation(4, 40), setup_start_ns=10, setup_end_ns=14,
        retirement_start_ns=30, retirement=dict(end_ns=39))
    artifact = decoder.artifact()
    sender = dict(sha256=artifact["sha256"], frames=4, final_count=4, worker=[123, 456],
                  transmitted_copy_events=4, listener_restored=True)
    files = {"result.json": r.ledger.normalize(report), "worker_trace.json": dict(copies=events),
             "copy_ledger.json": artifact, "observer_delta_sender.json": sender}
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value))
    return spec, files


def test_instrumented_copy_prefix_and_phase_audit(tmp_path):
    spec, _ = copy_fixture(tmp_path)
    report, _ = r.public_data(tmp_path, spec)
    r.copy_history(report, spec)


@pytest.mark.parametrize("setup,retirement", [(12, 12), (16, 16), (16, 8)])
def test_named_setup_and_unique_retirement_bytes_are_not_interchangeable(tmp_path, setup, retirement):
    spec, _ = copy_fixture(tmp_path, setup_bytes=setup, retirement_bytes=retirement)
    with pytest.raises(ValueError, match="movement differs"):
        r.public_data(tmp_path, spec)


@pytest.mark.parametrize("fault", ["count", "totals", "replay", "deleted", "direction", "wrong_phase"])
def test_copy_prefix_phase_and_direction_mutations_refuse(tmp_path, fault):
    spec, files = copy_fixture(tmp_path)
    if fault == "count":
        files["result.json"]["registered"]["copy_count"] = 0
    elif fault == "totals":
        files["result.json"]["registered"]["copy_totals"]["weight_h2d_bytes"] = 0
    elif fault == "replay":
        files["result.json"]["requests"][0]["after"]["copy_events"] = copy.deepcopy(files["result.json"]["registered"]["copy_events"])
    elif fault == "deleted":
        files["copy_ledger.json"]["events"].pop()
    elif fault == "direction":
        # Copy the immutable prefix to inject a semantic contradiction.
        report, _ = r.public_data(tmp_path, spec)
        report["registered"]["copy_events"] = [dict(event) for event in report["registered"]["copy_events"]]
        report["registered"]["copy_events"][0]["source_device"] = "cuda:0"
        with pytest.raises(ValueError, match="direction"):
            r.copy_history(report, spec)
        return
    elif fault == "wrong_phase":
        files["result.json"]["requests"][0]["request_start_ns"] = 22
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value))
    with pytest.raises(ValueError):
        r.public_data(tmp_path, spec)
