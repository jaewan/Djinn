"""Prospective CPU fixtures carry geometry only, never checkpoint qualification."""
import copy
import json

import pytest

from . import protocol as p
from OSDI_Evaluation.resubmission_replay.actual_roster.test_protocol import receipt_fixture


def scope_fixture(tmp_path, *, model="gpt2", stage="control", mode="instrumented", cache_capacity=1000):
    original = p.actual.make_scope(receipt_fixture(tmp_path))
    legacy = p.old_forward.protocol()
    snapshot = tmp_path / "models--gpt2" / "snapshots" / legacy["revision"]
    snapshot.mkdir(parents=True, exist_ok=True)
    cfg = dict(model_type="gpt2", n_layer=12, n_embd=768, n_head=12, n_positions=1024,
               vocab_size=50257, architectures=["GPT2LMHeadModel"])
    (snapshot / "config.json").write_text(json.dumps(cfg))
    (snapshot / "model.safetensors").write_bytes(b"test payload not a checkpoint")
    receipt = dict(schema=legacy["schema"], ready=True, source_unchanged=True, checkpoint=[
        dict(name=name, path=str(snapshot / name), bytes=(snapshot / name).stat().st_size,
             sha256=p.file_sha(snapshot / name)) for name in ("config.json", "model.safetensors")])
    return p.make_scope(original, legacy, receipt, model=model, stage=stage, mode=mode, cache_capacity=cache_capacity)


def test_original_roster_complete_raw_output_dtypes_and_inputs(tmp_path):
    spec = scope_fixture(tmp_path)
    assert list(spec["models"]) == ["gpt2", "phi2", "llama7b"]
    assert [p.contract(row)["output_shape"] for row in spec["models"].values()] == [[1, 128, 50257], [1, 128, 51200], [1, 128, 32000]]
    assert [row["output_dtype"] for row in spec["models"].values()] == ["torch.float16", "torch.float32", "torch.float32"]
    assert spec["models"]["gpt2"]["forward_input_ids"] == p.old_forward.INPUT_IDS
    assert p.cache_root(spec) == str(tmp_path)


def test_exact_control_pilot_phases_and_disk_budget(tmp_path):
    spec = scope_fixture(tmp_path, stage="pilot")
    assert p.phases(spec, "public") == p.phases(spec, "native") == ["warmup"] * 2 + ["measured"] * 5
    assert p.phases(spec, "reference") == ["oracle"] * 2
    assert p.output_disk_min_bytes(spec) == 3 * 7 * 128 * 50257 * 2 + 2 * 1024**3
    spec["stage"] = "control"
    assert p.phases(spec, "public") == ["qualification"]
    with pytest.raises(ValueError):
        p.phases(spec, "decode")


@pytest.mark.parametrize("fault", ["roster", "actual_input", "gpt_input", "dtype", "revision", "cache", "mode", "deadline", "budget", "mask_contract"])
def test_changed_scope_rejected(tmp_path, fault):
    spec = scope_fixture(tmp_path)
    if fault == "roster": del spec["models"]["gpt2"]
    elif fault == "actual_input": spec["models"]["phi2"]["forward_input_ids"][0] += 1
    elif fault == "gpt_input": spec["models"]["gpt2"]["forward_input_ids"][0] += 1
    elif fault == "dtype": spec["models"]["gpt2"]["output_dtype"] = "torch.float32"
    elif fault == "revision": spec["models"]["gpt2"]["revision"] = "f" * 40
    elif fault == "cache": spec["cache_capacity"] = False
    elif fault == "mode": spec["mode"] = "lean"
    elif fault == "deadline": spec["deadline_s"] = float("inf")
    elif fault == "budget": spec["client_host_limit_bytes"] = None
    elif fault == "mask_contract": spec["contract_sha256"] = "a" * 64
    with pytest.raises((ValueError, KeyError)):
        p.validate_scope(spec)


def test_contract_identity_separates_instrumentation_from_inputs(tmp_path):
    first = scope_fixture(tmp_path)
    second = scope_fixture(tmp_path, mode="lean", stage="pilot")
    assert first["contract_sha256"] == second["contract_sha256"]
    assert p.fingerprint(first) != p.fingerprint(second)
    assert second["copy_observation"] == "UNEVALUATED"
