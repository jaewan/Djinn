"""Bounded CPU structural checks; none qualifies an actual CUDA/13B run."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import native, protocol


@pytest.fixture(scope="module")
def scope():
    return protocol.small_scope(cuts=[10])


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=40, num_attention_heads=4, num_key_value_heads=4,
        pretraining_tp=1, max_position_embeddings=4096, attention_dropout=0.0,
        use_cache=False, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        result = LlamaForCausalLM(config).eval().to(torch.float16)
    return result


@pytest.fixture(scope="module")
def acquired(scope, model, tmp_path_factory):
    out = tmp_path_factory.mktemp("whitebox-native-unit-")
    return out, native.acquire_cut(scope, model, out, 10)


def inputs(scope):
    return (torch.tensor([scope["inputs"]["recipient_ids"]], dtype=torch.long),
        torch.tensor([scope["inputs"]["donor_ids"]], dtype=torch.long),
        {key: torch.tensor([scope["inputs"][key]], dtype=torch.long)
            for key in ("attention_mask", "position_ids")})


def pair(scope, model):
    recipient, donor, extra = inputs(scope)
    worker = native.RetainedLlama(model, protocol.fingerprint(scope["model"]))
    output, recipient_handle = worker.capture("owner", recipient, 9, **extra)
    del output
    output, donor_handle = worker.capture("owner", donor, 9, role="donor", **extra)
    del output
    return worker, recipient_handle, donor_handle


def member(snapshot, name, field="members"):
    return next(row for row in snapshot[field] if name in row["paths"])


def test_full_outputs_and_actual_layer_visits(acquired, scope):
    out, row = acquired
    assert set(row["outputs"]) == set(native.OUTPUT_STAGES)
    values = {}
    full = [f"block:{i}" for i in range(40)] + ["final_norm", "lm_head"]
    tail = [f"block:{i}" for i in range(10, 40)] + ["final_norm", "lm_head"]
    for stage, record in row["outputs"].items():
        value = torch.load(out/record["tensor_file"], map_location="cpu", weights_only=True)
        assert value.shape == torch.Size(scope["expected_output_shape"])
        assert value.dtype == torch.float32 and torch.isfinite(value).all()
        assert record["shape"] == list(value.shape)
        assert record["bytes"] == value.numel()*value.element_size()
        assert record["visits"] == (tail if stage in {
            "retained_identity", "retained_donor", "retained_identity_after"} else full)
        assert record["reference_only"] == stage.startswith("native")
        assert not record["grad_enabled"]
        assert record["start_ns"] <= record["output_ready_ns"] <= record["cpu_materialized_ns"] <= record["evidence_durable_ns"]
        values[stage] = value
    for stage in ("native_identity_2", "retained_capture", "retained_identity", "retained_identity_after"):
        assert torch.equal(values["native_identity_1"], values[stage])
    for stage in ("native_donor_2", "retained_donor"):
        assert torch.equal(values["native_donor_1"], values[stage])
    assert torch.equal(values["native_donor_capture"], values["retained_donor_capture"])
    assert not torch.equal(values["native_identity_1"], values["native_donor_1"])
    assert len(list(out.glob("*.pt"))) == 10


def test_cpu_unit_observations_never_claim_cuda(acquired):
    _, row = acquired
    assert row["physical_scope"] == "cpu_unit_fixture"
    assert row["parking"]["prepark_gpu_tensor_refs_observed"] == 0
    assert row["parking"]["before"]["cuda_allocated_bytes"] is None
    for output in row["outputs"].values():
        assert output["gpu_event_ms"] is None
        assert output["output_d2h_payload_bytes"] == 0
        assert output["client_response_ns"] is None
    for snapshot in row["states"]["retained"].values():
        assert snapshot["physical_scope"] == "cpu_unit_fixture"
        assert snapshot["current_device_bytes"] == snapshot["all_owned_device_bytes"] == 0
        assert snapshot["transfer_bytes"]["park_d2h"] == snapshot["transfer_bytes"]["restore_h2d"] == 0
        assert snapshot["memory"]["cuda_reserved_bytes"] is None


def test_real_cleanup_and_formerly_valid_control_handle(acquired):
    _, row = acquired
    cleanup = row["cleanup"]
    assert cleanup["retained_states"] == cleanup["retained_host_images"] == cleanup["parked_handles"] == 0
    assert cleanup["observed_tensor_refs"] > 0 and cleanup["live_tensor_refs"] == 0
    assert cleanup["observed_output_refs"] == 10 and cleanup["live_output_refs"] == 0
    assert [control["name"] for control in row["controls"]] == ["foreign_owner", "stale_handle"]
    for control, kind in zip(row["controls"], ("PermissionError", "KeyError")):
        assert control["handle"] == row["handles"]["retained_recipient"]
        assert control["request"] == {"op": "resume", "handle": control["handle"], "update": "identity"}
        assert control["exception_type"] == kind and control["error"]
        assert not control["output_produced"] and control["visits"] == []
    assert row["controls"][0]["requested_owner"] != row["owner"]
    assert row["controls"][1]["requested_owner"] == row["owner"]


def test_host_images_immutable_and_separately_observed(acquired):
    _, row = acquired
    snapshots = row["states"]["retained"]
    assert set(snapshots) == set(native.PHASES)
    assert snapshots["captured"]["authoritative_host_members"] == []
    assert snapshots["captured"]["immutable_host_images"] == 0
    parked = snapshots["parked"]
    assert parked["immutable_host_images"] == 2 and len(parked["parked_handles"]) == 2
    assert parked["current_host_bytes"] == parked["authoritative_host_bytes"] == parked["all_owned_host_bytes"]
    for name in ("recipient.hidden", "donor.hidden"):
        initial = member(parked, name, "authoritative_host_members")
        assert initial["content_sha256"] == member(parked, name)["content_sha256"]
        for phase in ("restored", "identity", "donor", "identity_after"):
            snapshot = snapshots[phase]
            assert snapshot["parked_handles"] == []
            host = member(snapshot, name, "authoritative_host_members")
            current = member(snapshot, name)
            assert host["content_sha256"] == current["content_sha256"] == initial["content_sha256"]
            assert host["storage_id"] != current["storage_id"]
    assert member(parked, "donor.hidden")["shape"] == [1, 1, 32]
    assert member(parked, "recipient.hidden")["shape"] == [1, 128, 32]


def test_host_only_mutation_is_visible_after_restore(scope, model):
    worker, handle, _ = pair(scope, model)
    try:
        worker.park_owner("owner"); worker.restore_owner("owner")
        before = worker.snapshot("owner")
        worker.host_images[handle]["hidden"][0, 0, 0] += 1
        after = worker.snapshot("owner")
        assert member(before, "recipient.hidden")["content_sha256"] == member(after, "recipient.hidden")["content_sha256"]
        assert member(before, "recipient.hidden", "authoritative_host_members")["content_sha256"] != member(after, "recipient.hidden", "authoritative_host_members")["content_sha256"]
    finally:
        worker.close("owner")


def test_context_aliases_survive_one_copy_and_stats_do_not_hash(scope, model, monkeypatch):
    worker, handle, _ = pair(scope, model)
    try:
        before = worker.snapshot("owner")
        aliased = [row for row in before["members"] if len(row["paths"]) > 1]
        assert aliased, "actual observed Llama contexts must include repeated tensor objects"
        worker.park_owner("owner"); worker.restore_owner("owner")
        after = worker.snapshot("owner")
        assert {tuple(row["paths"]) for row in before["members"]} == {tuple(row["paths"]) for row in after["members"]}
        monkeypatch.setattr(native, "_member", lambda *a, **k: (_ for _ in ()).throw(AssertionError("stats hashed current state")))
        stats = worker.stats("owner")
        assert stats["accounting_scope"] == "current_state_only_excludes_separate_authoritative_host_images"
        monkeypatch.setattr(worker, "_transfer_tree", lambda *a, **k: (_ for _ in ()).throw(AssertionError("resume copied context")))
        copies = deepcopy(worker.transfer_bytes)
        output = worker.resume("owner", handle)
        assert output.shape == (1, 128, 128) and worker.transfer_bytes == copies
    finally:
        worker.close("owner")


def test_missing_authoritative_image_refuses_without_forward(scope, model):
    worker, handle, _ = pair(scope, model)
    try:
        worker.park_owner("owner")
        del worker.host_images[handle]
        with pytest.raises(ValueError, match="authoritative retained host image missing"):
            native.observe(model, lambda: worker.restore_owner("owner"))
        with pytest.raises(ValueError, match="recipient not restored"):
            worker.resume("owner", handle)
    finally:
        worker.close("owner")


def test_owner_close_cannot_delete_other_owner(scope, model):
    recipient, _, extra = inputs(scope)
    worker = native.RetainedLlama(model, "model")
    try:
        output, handle = worker.capture("owner", recipient, 9, **extra)
        del output
        assert worker.close("foreign")["checkpoints"] == 0
        assert worker._get("owner", handle).owner == "owner"
        assert worker.close("owner")["checkpoints"] == 0
    finally:
        worker.close("owner")


def test_bad_output_shape_is_preserved_not_normalized(scope, model, tmp_path, monkeypatch):
    original = native.RetainedLlama.resume
    monkeypatch.setattr(native.RetainedLlama, "resume", lambda self, *a, **k: original(self, *a, **k)[:, -1:, :])
    row = native.acquire_cut(scope, model, tmp_path, 10)
    bad = row["outputs"]["retained_identity"]
    assert bad["shape"] == [1, 1, 128]
    assert torch.load(tmp_path/bad["tensor_file"], weights_only=True).shape == (1, 1, 128)
    assert row["outputs"]["native_identity_1"]["shape"] == scope["expected_output_shape"]


def test_retained_tensor_leak_is_observed(scope, model, tmp_path, monkeypatch):
    original, leaked = native.RetainedLlama.close, []
    def leaking_close(self, owner):
        leaked.append(next(self.owned_tensors(owner)))
        return original(self, owner)
    monkeypatch.setattr(native.RetainedLlama, "close", leaking_close)
    try:
        row = native.acquire_cut(scope, model, tmp_path, 10)
        assert row["cleanup"]["retained_states"] == 0
        assert row["cleanup"]["live_tensor_refs"] > 0
    finally:
        leaked.clear()


def test_actual_model_geometry_and_mixed_precision_are_observed(scope, model, monkeypatch):
    observed = native.validate_model(scope, model, torch.device("cpu"))
    assert observed["parameter_count"] == 363
    assert observed["parameter_dtype"] == "torch.float16"
    wrong = deepcopy(scope)
    wrong["model"]["hidden_size"] = 5120
    with pytest.raises(ValueError, match="hidden_size"):
        native.validate_model(wrong, model, torch.device("cpu"))
    parameter = next(model.parameters())
    original = parameter.data
    try:
        parameter.data = parameter.data.float()
        with pytest.raises(ValueError, match="precision/device/attention"):
            native.validate_model(scope, model, torch.device("cpu"))
    finally:
        parameter.data = original
    monkeypatch.setattr(model.config, "_attn_implementation", "sdpa")
    with pytest.raises(ValueError, match="precision/device/attention"):
        native.validate_model(scope, model, torch.device("cpu"))


def test_caps_keep_owned_allocation_and_driver_headroom_distinct(scope):
    observed = {"rss_bytes": 1, "peak_rss_bytes": 2,
        "cuda_allocated_bytes": 4*1024**3, "cuda_peak_allocated_bytes": 4*1024**3,
        "cuda_peak_reserved_bytes": 4*1024**3, "driver_free_bytes": 4*1024**3}
    native._caps(scope, observed)
    for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
        wrong = dict(observed); wrong[key] += 1
        with pytest.raises(ValueError, match="own CUDA"):
            native._caps(scope, wrong)
    wrong = dict(observed); wrong["driver_free_bytes"] -= 1
    with pytest.raises(ValueError, match="headroom"):
        native._caps(scope, wrong)


def test_fresh_native_import_and_absent_checkpoint_fail_before_cuda(tmp_path):
    script = """
import json,sys,torch
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import native,protocol
assert not any(k=='djinn' or k.startswith('djinn.') for k in sys.modules)
r=native.run(protocol.small_scope(),sys.argv[1])
assert not r['completed'] and 'absolute materialized checkpoint path required' in r['error']
assert not torch.cuda.is_initialized()
assert not r['final']['model_ref_observed'] and r['final']['parameter_refs_observed']==0
assert not r['final']['djinn_imported']
assert r['environment']['transformers']=='4.44.2'
print(json.dumps({'cpu_refusal':True,'gpu_qualification':False}))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[3], env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    assert json.loads(result.stdout)["cpu_refusal"]
    saved = json.loads((tmp_path/"result.json").read_text())
    assert not saved["completed"] and not saved["actual_model_qualified"]


def test_run_never_overwrites_existing_result(scope, tmp_path):
    path = tmp_path/"result.json"
    path.write_text("original\n")
    with pytest.raises(ValueError, match="fresh output"):
        native.run(scope, tmp_path)
    assert path.read_text() == "original\n"
