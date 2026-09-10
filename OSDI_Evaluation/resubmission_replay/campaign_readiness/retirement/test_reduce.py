"""Invented CPU records discriminate reader failure classes; no GPU evidence."""
import copy
import hashlib
import json
from pathlib import Path
import struct
from unittest.mock import patch

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.campaign_readiness.switching import test_reduce as inherited
from . import protocol as p, reduce as r


def wire_bytes(value, metrics):
    metadata = json.dumps(dict(status="success", result_structure=None, metrics=metrics)).encode()
    shape, dtype = json.dumps(list(value.shape)).encode(), str(value.dtype).encode()
    payload = value.numpy().tobytes()
    return (bytes([2]) + struct.pack(">I", len(metadata)) + bytes([1]) + metadata
        + struct.pack(">I", len(shape)) + shape + struct.pack(">I", len(dtype)) + dtype
        + struct.pack(">Q", len(payload)) + payload)


def scope_from_control(control, mode):
    links = {}
    for stage, count in (("control12", 42), ("full200pilot", 418)):
        old = {**p.switching.fixed_fields(stage), "models": control["models"],
            "asset_receipt_sha256": control["asset_receipt_sha256"], "accepted_qualification": control["accepted_qualification"]}
        links[stage] = dict(directory=str(Path(control["accepted_qualification"]["directory"]).parent / stage),
            stage=stage, manifest_sha256="a"*64, reduction_sha256="b"*64,
            scope_sha256=p.fingerprint(old), qualified_checks=count)
    return p.make_scope(control, links, mode)


def scaled(value):
    if isinstance(value, dict):
        return {key: item * 100_000 if key.endswith("_ns") and type(item) is int else scaled(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [scaled(item) for item in value]
    return value


def raw_fixture(tmp_path, mode="copy_back"):
    raw, outputs = inherited.raw_fixture(tmp_path)
    spec = scope_from_control(raw["spec"], mode)
    raw = scaled(raw)
    raw["spec"] = spec
    public, baseline, worker = raw["public"], raw["baseline"], raw["worker"]
    baseline["spec"] = {**copy.deepcopy(spec), "retirement_mode": "copy_back"}
    public["schema"] = p.SCHEMA
    events = []
    for win in r.lifecycle_windows(public):
        clock = win["start_ns"] + 10
        for (kind, direction, size), count in sorted(r.expected_copies(spec, win).items()):
            for _ in range(count):
                events.append(dict(role=kind, direction=direction, bytes=size,
                    source_device="cpu" if direction == "h2d" else "cuda:0",
                    target_device="cuda:0" if direction == "h2d" else "cpu",
                    start_ns=clock, end_ns=clock + 1, operation="Tensor.copy_",
                    completion="invented CPU record; not observed DMA"))
                clock += 2
    worker["copies"] = events
    fingerprints = public["fingerprints"]
    instances = {key: public["warm_start"]["models"][fp]["instance"] for key, fp in fingerprints.items()}
    identities, image_rows = {}, {}
    for model_index, key in enumerate(p.KEYS):
        rows = []
        geometry = r.actual.geometry(key, spec["models"][key]["config"])
        for index, (name, tensor) in enumerate(geometry["parameters"].items()):
            strides, running = [], 1
            for dimension in reversed(tensor["shape"]):
                strides.insert(0, running)
                running *= dimension
            storage = 500_000_000 + model_index * 10_000 + index
            identities[(fingerprints[key], name)] = storage
            rows.append(dict(name=name, shape=tensor["shape"], dtype=tensor["dtype"], device="cpu", pinned=True,
                storage_id=storage, storage_bytes=tensor["bytes"], logical_bytes=tensor["bytes"],
                stride=strides, storage_offset=0, alias_group=index, object_alias_group=index,
                parameter_identity=700_000_000 + model_index * 10_000 + index))
        image_rows[key] = dict(fingerprint=fingerprints[key], revision=spec["models"][key]["revision"], generation=1,
            model_identity=instances[key], model_id=spec["models"][key]["model_id"], valid=True, released=False,
            active=False, retired=True, tensors=rows, logical_parameter_bytes=geometry["weight_bytes"],
            unique_storage_bytes=geometry["weight_bytes"], image_view_count=len(rows))
    sequence = [(public["initial"], set())]
    seen = set()
    for row in public["setup"]:
        sequence += [(row["before"], set(seen)), (row["registered"], set(seen))]
        seen.add(row["model"])
        sequence.append((row["after"], set(seen)))
    sequence.append((public["warm_start"], set(seen)))
    for row in public["requests"]:
        sequence.extend(((row["before"], set(seen)), (row["after"], set(seen))))
    sequence.extend(((public["trace_end"], set(seen)), (public["final"], set(seen))))
    provider = "r9ak-" + "1"*32
    observed = {}
    for obs, keys in sequence:
        prefix = [event for event in events if event["end_ns"] <= obs["monotonic_ns"]]
        obs.update(copy_count=len(prefix), copy_events=prefix,
            copy_totals={kind: sum(event["bytes"] for event in prefix
                if event["role"] + "_" + event["direction"] + "_bytes" == kind) for kind in r.COPY_KEYS})
        union = {}
        def add(storage, size, pin, owner, kind):
            value = union.setdefault(storage, dict(storage_id=storage, storage_bytes=size, pinned=pin, owners=[], kinds=[]))
            value["owners"].append(owner)
            if kind not in value["kinds"]:
                value["kinds"].append(kind)
        images = []
        for key in p.KEYS:
            if key not in keys:
                continue
            image = copy.deepcopy(image_rows[key])
            image["active"] = fingerprints[key] in obs["registrations"]
            image["retired"] = not image["active"]
            images.append(image)
            for part in image["tensors"]:
                add(part["storage_id"], part["storage_bytes"], True,
                    f"image:{image['fingerprint']}:{part['name']}", "authoritative_image")
        model_storage = {}
        for fp, model in obs["models"].items():
            for kind in ("parameters", "buffers"):
                for part in model[kind]:
                    if part["device"] == "cpu":
                        if kind == "parameters" and (fp, part["name"]) in identities:
                            part["storage"] = identities[(fp, part["name"])]
                        part.setdefault("pinned", False)
                        model_storage[part["storage"]] = part["storage_bytes"]
                        add(part["storage"], part["storage_bytes"], part["pinned"],
                            f"model:{fp}:{kind}:{part['name']}", kind)
        obs["known_model_host_storage_bytes"] = sum(model_storage.values())
        count = len(observed) + 1
        # Inherited fixtures duplicate equivalent snapshots by value. Actual
        # acquisition reuses prior snapshots; stable clock identifies those.
        serial = observed.setdefault(obs["monotonic_ns"], count)
        inventory = dict(schema="r9ak-retirement-images/1", mode=mode,
            provider_identity=provider if len(keys) == 3 else None, released=False, poisoned=False, images=images,
            logical_parameter_bytes=sum(x["logical_parameter_bytes"] for x in images),
            unique_storage_bytes=sum(x["unique_storage_bytes"] for x in images),
            image_view_count=sum(len(x["tensors"]) for x in images))
        owner_union = dict(schema="r9ak-image-model-host-storage-union/1",
            storages=sorted(union.values(), key=lambda row: row["storage_id"]),
            unique_storage_bytes=sum(x["storage_bytes"] for x in union.values()),
            known_pinned_storage_bytes=sum(x["storage_bytes"] for x in union.values() if x["pinned"]),
            image_unique_storage_bytes=inventory["unique_storage_bytes"], all_process_cuda_pinned_bytes=None)
        obs["retirement_images"] = dict(schema="r9ak-worker-image-observation/1", mode=mode,
            observation=serial, forward_count=obs["forward_count"], provider_installed=len(keys) == 3,
            inventory=inventory, ownership_before_final_release=None, owner_union=owner_union,
            final_integrity=None, release=None, start_ns=obs["monotonic_ns"] + 1, end_ns=obs["monotonic_ns"] + 2)
    for row in public["requests"]:
        copies = [event for event in events if row["before"]["monotonic_ns"] < event["end_ns"] <= row["after"]["monotonic_ns"]]
        row["copy_bytes"] = {key: sum(event["bytes"] for event in copies
            if event["role"] + "_" + event["direction"] + "_bytes" == key) for key in r.COPY_KEYS}
        row.update(row["copy_bytes"])
        row["operations"] = [op for op in row["operations"] if op["kind"] not in {"h2d", "d2h"}]
        for event in copies:
            enclosing = next(op for op in row["operations"] if op["kind"] in {"retire", "reactivate"}
                and op["start_ns"] <= event["start_ns"] < event["end_ns"] <= op["end_ns"])
            row["operations"].append(dict(kind=event["direction"], role=enclosing["role"], bytes=event["bytes"],
                tensor_role=event["role"], start_ns=event["start_ns"], end_ns=event["end_ns"], completion=event["completion"]))
    final_before = copy.deepcopy(public["final"]["retirement_images"]["inventory"])
    integrity_images = []
    for image in final_before["images"]:
        integrity_images.append(dict(fingerprint=image["fingerprint"], revision=image["revision"], generation=1,
            verified=True, digests=[dict(alias_group=part["alias_group"], bytes=part["storage_bytes"], sha256="a"*64)
                for part in image["tensors"]]))
    initial_integrity = dict(verified=True, phase="initial", provider_identity=provider, images=integrity_images)
    final_integrity = {**copy.deepcopy(initial_integrity), "phase": "verification"}
    after = copy.deepcopy(final_before)
    after.update(released=True, logical_parameter_bytes=0, unique_storage_bytes=0, image_view_count=0)
    for image in after["images"]:
        image.update(released=True, tensors=[], logical_parameter_bytes=0, unique_storage_bytes=0, image_view_count=0)
    release = dict(released=True, provider_identity=provider, owned_views_before=final_before["image_view_count"],
        weakref_views_alive_after=0, remaining_image_storage_bytes=0)
    public["final"]["retirement_images"].update(inventory=after, ownership_before_final_release=final_before,
        final_integrity=final_integrity, release=release)
    lifecycle, provider_events = [], []
    windows = [win for win in r.lifecycle_windows(public) if win["action"] in {"retire", "reactivate"}]
    for win, old in zip(windows, worker["lifecycle"]):
        key, fp = win["model"], fingerprints[win["model"]]
        phase = "terminal" if win["phase"] == "final_retirement" else win["phase"]
        receipt = dict(device_synchronized=True, retired=True, host_detached=True)
        geo = r.actual.geometry(key, spec["models"][key]["config"])
        event = dict(action=win["action"], phase=phase, model=key, fingerprint=fp,
            revision=spec["models"][key]["revision"], model_identity=instances[key], mode=mode,
            provider_identity=None if phase == "setup" else provider, success=True,
            start_ns=old["start_ns"] + 10, operation_end_ns=old["start_ns"] + 30,
            end_ns=old["end_ns"] - 10, receipt=receipt)
        if phase == "setup":
            event.update(image_capture_start_ns=old["start_ns"] + 40,
                image_capture_end_ns=old["start_ns"] + 50, image=image_rows[key])
            if key == p.KEYS[-1]:
                event.update(provider_install_start_ns=old["start_ns"] + 60,
                    provider_install_end_ns=old["start_ns"] + 70, installed_provider_identity=provider)
        elif win["action"] == "reactivate":
            receipt.update(reactivated=True, model_id=fp, host_checkpoint_reused=True,
                resident_h2d_payload_bytes=geo["weight_bytes"], buffer_h2d_payload_bytes=geo["aux_bytes"],
                streamed_payload_bytes_per_pass=0)
            provider_events.append(dict(event="reactivated", fingerprint=fp, generation=1,
                provider_identity=provider, mode=mode))
        elif win["action"] == "retire":
            copied = mode == "copy_back"
            selection = dict(schema="r9ak-retirement-selection/1", mode=mode, provider_identity=provider,
                fingerprint=fp, revision=spec["models"][key]["revision"], generation=1,
                candidate_resident_weight_bytes=geo["weight_bytes"],
                copied_resident_weight_bytes=geo["weight_bytes"] if copied else 0,
                resident_copy_calls=len(geo["parameters"]) if copied else 0, source_preparation_ns=1,
                sources=[dict(name=name, bytes=part["bytes"], source_storage_id=identities[(fp, name)],
                    selected=True, copied=copied) for name, part in geo["parameters"].items()])
            receipt.update(retirement_image=selection, resident_d2h_bytes=selection["copied_resident_weight_bytes"],
                auxiliary_d2h_bytes=geo["aux_bytes"])
            provider_events.append(selection)
        old["receipt"] = receipt
        lifecycle.append(event)
    raw["images"] = dict(schema="r9ak-worker-retirement-images/1", mode=mode, provider_identity=provider,
        completed=True, generation_completed=12, observations=len(observed), events=lifecycle, provider_events=provider_events,
        initial_integrity=initial_integrity, final_integrity=final_integrity, final_before_release=final_before,
        final_after_release=after, release=release, adapters_restored=True, failure=None,
        worker_end_ns=public["final"]["retirement_images"]["end_ns"] + 100)
    return raw, outputs


def body(raw, outputs):
    spec, public, baseline, worker = (raw[key] for key in ("spec", "public", "baseline", "worker"))
    refs = r.reference_audit(spec, raw["native"], lambda name: outputs[("reference", name)])
    r.history(spec, public, public=True)
    r.history(spec, baseline, public=False)
    for index in range(12):
        r.request(spec, raw["native"], refs, baseline, index, lambda name: outputs[("baseline", name)], public=False)
        r.request(spec, raw["native"], refs, public, index, lambda name: outputs[("public", name)], public=True, worker=worker,
            wire_load=lambda row, identity: (outputs[("public", row["complete_decoded_response"]["result"]["tensor_file"])],
                {"metrics": row["metrics"], "message": row["complete_decoded_response"].get("message")}))
    r.public_boundaries(spec, public, worker)
    r.baseline_boundaries(baseline["spec"], baseline, raw["native_lifecycle"])
    return r.copy_history(spec, public, worker), r.image_lifetime(spec, public, worker, raw["images"])


@pytest.mark.parametrize("mode", p.MODES)
def test_full_invented_record_qualifies_only_exact_mode_specific_copies(tmp_path, mode):
    raw, outputs = raw_fixture(tmp_path, mode)
    movement, images = body(raw, outputs)
    assert images["physical_image_bytes_through_trace"] == r.IMAGE_BYTES
    assert movement["phases"]["trace"]["candidate_resident_weight_retirement_bytes"] == 46_996_494_336
    assert movement["phases"]["trace"]["copy_api_bytes"]["weight_d2h_bytes"] == (46_996_494_336 if mode == "copy_back" else 0)
    assert movement["phases"]["trace"]["copy_api_bytes"]["buffer_d2h_bytes"] == 8_415_744
    assert movement["phases"]["final_retirement"]["copy_api_bytes"]["buffer_d2h_bytes"] == 8_398_848


@pytest.fixture
def raw(tmp_path):
    return raw_fixture(tmp_path)


@pytest.mark.parametrize("fault", ["logits", "ids", "owner", "close", "model", "d2h_unknown", "wrong_mode",
    "prefix_stale", "prefix_missing", "late_copy", "copy_omitted", "extra_copy", "same_sum_wrong_event_shapes",
    "aux_skipped", "baseline_copied", "missing_terminal_native_release"])
def test_complete_output_copy_history_mutations_fail(raw, fault):
    record, outputs = raw
    public, worker = record["public"], record["worker"]
    row = public["requests"][3]
    if fault == "logits":
        name = ("public", row["logits_file"])
        outputs[name] = outputs[name].clone()
        outputs[name][0, 0, -1] += 1
    elif fault == "ids": row["generated_ids"] = row["generated_ids"][:-1]
    elif fault == "owner": row["owner"] = "foreign"
    elif fault == "close": row["close"]["status"] = "error"
    elif fault == "model": row["model"] = "phi2"
    elif fault == "d2h_unknown": row["weight_d2h_bytes"] = None
    elif fault == "wrong_mode": record["spec"]["retirement_mode"] = "reuse_image"
    elif fault == "prefix_stale":
        for key in ("copy_count", "copy_events", "copy_totals"):
            row["after"][key] = row["before"][key]
    elif fault == "prefix_missing": row["after"]["copy_events"] = row["after"]["copy_events"][:-1]
    elif fault == "late_copy": worker["copies"][0]["end_ns"] = public["final"]["monotonic_ns"] + 1
    elif fault == "copy_omitted": worker["copies"].pop()
    elif fault == "extra_copy": worker["copies"].append(copy.deepcopy(worker["copies"][-1]))
    elif fault == "same_sum_wrong_event_shapes":
        worker["copies"][0]["bytes"] += 2
        worker["copies"][1]["bytes"] -= 2
    elif fault == "aux_skipped":
        worker["copies"] = [x for x in worker["copies"] if x["role"] != "buffer"]
    elif fault == "baseline_copied": record["native_lifecycle"]["events"][2]["result"] = {"weight_d2h_bytes": 8, "buffer_d2h_bytes": 0}
    elif fault == "missing_terminal_native_release": record["native_lifecycle"]["events"].pop()
    with pytest.raises((ValueError, KeyError, TypeError, IndexError)):
        body(record, outputs)


@pytest.mark.parametrize("fault", ["resident_image_missing", "alias_doublecount", "unpinned", "ring_alias", "revision",
    "generation", "model_identity", "parameter_identity", "stride", "offset", "provider", "missing_counter",
    "host_union", "host_unknown_as_zero", "digest", "digest_coverage", "wrong_source", "constant_zero", "copy_calls",
    "selected_false", "release", "live_weakref", "owned_view_count", "provider_events", "adapter", "fence"])
def test_owner_image_selection_mutations_fail(raw, fault):
    record, outputs = raw
    images, public = record["images"], record["public"]
    wrapper = public["requests"][0]["after"]["retirement_images"]
    inventory = wrapper["inventory"]
    image = next(x for x in inventory["images"] if x["active"])
    tensor = image["tensors"][0]
    selection = next(event for event in images["provider_events"] if event.get("schema") == "r9ak-retirement-selection/1")
    if fault == "resident_image_missing": inventory["images"].remove(image)
    elif fault == "alias_doublecount": inventory["unique_storage_bytes"] += tensor["logical_bytes"]
    elif fault == "unpinned": tensor["pinned"] = False
    elif fault == "ring_alias": tensor["storage_id"] = public["requests"][0]["after"]["ring_storage"]
    elif fault == "revision": image["revision"] = "f"*40
    elif fault == "generation": image["generation"] += 1
    elif fault == "model_identity": image["model_identity"] += 1
    elif fault == "parameter_identity": tensor["parameter_identity"] += 1
    elif fault == "stride": tensor["stride"][0] += 1
    elif fault == "offset": tensor["storage_offset"] = 1
    elif fault == "provider": inventory["provider_identity"] = "r9ak-" + "2"*32
    elif fault == "missing_counter": inventory["unique_storage_bytes"] = None
    elif fault == "host_union": wrapper["owner_union"]["storages"][0]["owners"] = []
    elif fault == "host_unknown_as_zero": wrapper["owner_union"]["all_process_cuda_pinned_bytes"] = 0
    elif fault == "digest": images["final_integrity"]["images"][0]["digests"][0]["sha256"] = "b"*64
    elif fault == "digest_coverage": images["initial_integrity"]["images"][0]["digests"].pop()
    elif fault == "wrong_source": selection["sources"][0]["source_storage_id"] += 1
    elif fault == "constant_zero": selection["copied_resident_weight_bytes"] = 0
    elif fault == "copy_calls": selection["resident_copy_calls"] = 0
    elif fault == "selected_false": selection["sources"][0]["selected"] = False
    elif fault == "release": images["release"]["released"] = False
    elif fault == "live_weakref": images["release"]["weakref_views_alive_after"] = 1
    elif fault == "owned_view_count": images["release"]["owned_views_before"] -= 1
    elif fault == "provider_events": images["provider_events"].pop()
    elif fault == "adapter": images["adapters_restored"] = False
    elif fault == "fence": next(e for e in images["events"] if "retirement_image" in e["receipt"])["receipt"]["device_synchronized"] = False
    with pytest.raises((ValueError, KeyError, TypeError, IndexError)):
        body(record, outputs)


@pytest.mark.parametrize("key", p.KEYS)
@pytest.mark.parametrize("fault", [None, "last_value", "truncated", "trailing", "metadata", "geometry"])
def test_independent_original_wire_parser_checks_all_bytes(tmp_path, key, fault):
    spec = scope_from_control(inherited.scope_fixture(tmp_path / "scope"), "copy_back")
    identity = spec["models"][key]
    value = torch.arange(identity["config"]["vocab_size"], dtype=torch.float32).reshape(1, 1, -1)
    raw = wire_bytes(value, {"session_id": "owned"})
    if fault == "truncated": raw = raw[:-1]
    elif fault == "trailing": raw += b"x"
    elif fault == "metadata": raw = raw[:5] + bytes([0]) + raw[6:]
    elif fault == "geometry": raw = wire_bytes(value[..., :-1], {"session_id": "owned"})
    elif fault == "last_value": raw = raw[:-4] + struct.pack("<f", -1)
    path = tmp_path / "frame.wire"
    path.write_bytes(raw)
    if fault in {None, "last_value"}:
        result, metadata = r.decode_wire(path, identity)
        assert metadata["metrics"]["session_id"] == "owned"
        if fault == "last_value":
            with pytest.raises(ValueError): r.actual.equal(result, value, list(value.shape))
        else:
            r.actual.equal(result, value, list(value.shape))
    else:
        with pytest.raises((ValueError, KeyError)):
            r.decode_wire(path, identity)


def test_explicit_compatibility_never_rewrites_reference_scope(raw):
    record, _ = raw
    reference = copy.deepcopy(record["spec"])
    candidate = {**copy.deepcopy(reference), "retirement_mode": "reuse_image"}
    before = copy.deepcopy(reference)
    r.compatible(reference, candidate)
    assert reference == before and reference["retirement_mode"] == "copy_back"
    candidate["worker_environment"]["GENIE_VMU_TEXT_CAP_GB"] = "27"
    with pytest.raises(ValueError): r.compatible(reference, candidate)


@pytest.mark.parametrize("fault", [None, "lane", "module", "scope", "peer", "cleanup", "unknown_gpu", "unknown_host"])
def test_guard_adapter_requires_exact_retirement_sources_and_resources(tmp_path, fault):
    path, capture, old, state, census, observed = inherited.guard_fixture(tmp_path)
    spec = scope_from_control(old, "copy_back")
    scope = Path(state["scope_binding"]["scope_path"])
    scope.write_text(json.dumps(spec))
    state["scope_binding"].update(lane="retirement", scope_sha256=p.fingerprint(spec), scope_file_sha256=r.digest(scope))
    state["command"][3] = r.MODULE
    if fault == "lane": state["scope_binding"]["lane"] = "switching"
    elif fault == "module": state["command"][3] = "untrusted.module"
    elif fault == "scope": state["scope_binding"]["scope_sha256"] = "0"*64
    elif fault == "peer": observed["peers"] = [{"pid": 7, "memory_bytes": 1}]
    elif fault == "cleanup": state["group_cleanup"]["active_remaining"] = [123]
    elif fault == "unknown_gpu": observed["own_gpu_bytes"] = None
    elif fault == "unknown_host": observed["own_host_rss_bytes"] = None
    census.write_text(json.dumps(observed) + "\n")
    state["census_sha256"] = r.digest(census)
    path.write_text(json.dumps(state))
    if fault is None:
        assert r.guard_check(path, capture, spec, "public")["samples"] == 1
    else:
        with pytest.raises((ValueError, KeyError, TypeError)):
            r.guard_check(path, capture, spec, "public")


def test_missing_prerequisite_and_unrecognized_incremental_gate_fail_closed(tmp_path):
    with pytest.raises(ValueError): r.evaluate({}, through="skip_to_good_mode")
    with pytest.raises(KeyError): r.evaluate({}, through="reference")
    checks = r.Checks()
    checks("absent", lambda: r.read(tmp_path / "missing.json"))
    result = r.outcome(checks, through="reference")
    assert not result["qualified"] and not result["experiment_complete"]
    assert result["checks"][0]["status"] == "UNEVALUATED"
    assert result["selected_roles"] == ["reference"] and result["qualified_roles"] == []


def test_paired_contrast_keeps_both_chronological_directions(raw):
    record, outputs = raw
    summary = r.public_timings(record["spec"], record["public"], record["worker"])
    summary["images"] = r.image_lifetime(record["spec"], record["public"], record["worker"], record["images"])
    pairs = r.paired_summaries({name: copy.deepcopy(summary) for name in r.ORDER[2:]})
    assert [row["chronological"] for row in pairs] == [["copy_back_0", "reuse_image_0"], ["reuse_image_1", "copy_back_1"]]
    assert all(len(pair["requests"]) == 12 for pair in pairs)
    assert all(pair["response_ratio"] == 1 for pair in pairs)
    changed = copy.deepcopy(summary)
    changed["images"]["image_content_comparison"][0]["digests"][0]["sha256"] = "b"*64
    with pytest.raises(ValueError, match="paired image"):
        r.paired_summaries({"copy_back_0": summary, "reuse_image_0": changed})


def test_real_current_serializer_bytes_are_independently_read(tmp_path):
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    identity = {"config": {"vocab_size": 7}}
    value = torch.arange(7, dtype=torch.float32).reshape(1, 1, 7)
    payload = ModelExecutionSerializer.serialize_execute_response(value, metrics={"session_id": "owned"})
    path = tmp_path / "actual.wire"
    path.write_bytes(payload)
    decoded, metadata = r.decode_wire(path, identity)
    assert torch.equal(value, decoded) and metadata["metrics"] == {"session_id": "owned"}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("fault", ["missing_reactivation", "extra_reactivation", "wrong_reactivation_owner", "missing_reactivation_fence"])
def test_provider_epoch_history_requires_every_actual_reactivation(raw, fault):
    record, outputs = raw
    artifact = record["images"]
    index = next(i for i, event in enumerate(artifact["provider_events"]) if event.get("event") == "reactivated")
    if fault == "missing_reactivation": artifact["provider_events"].pop(index)
    elif fault == "extra_reactivation": artifact["provider_events"].append(copy.deepcopy(artifact["provider_events"][index]))
    elif fault == "wrong_reactivation_owner": artifact["provider_events"][index]["fingerprint"] = "foreign"
    else: next(event for event in artifact["events"] if event["action"] == "reactivate")["receipt"]["device_synchronized"] = False
    with pytest.raises(ValueError):
        body(record, outputs)


def test_treatment_zero_cannot_be_deduced_from_boolean_selection_only(tmp_path):
    record, outputs = raw_fixture(tmp_path, "reuse_image")
    body(record, outputs)
    assert all(e["copied_resident_weight_bytes"] == 0 for e in record["images"]["provider_events"] if "schema" in e)
    record["worker"]["copies"] = None
    with pytest.raises(ValueError, match="complete copy history missing"):
        r.copy_history(record["spec"], record["public"], record["worker"])
