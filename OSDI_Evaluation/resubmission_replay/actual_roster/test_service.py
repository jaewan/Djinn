"""Bounded CPU control-flow checks; not public/GPU qualification evidence."""
import asyncio
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.actual_roster import service


def spec():
    return {"schema": "r9ai-actual-roster/1", "ports": {"control": 16980, "data": 16981,
        "client_control": 16982, "client_data": 16983, "observer": 16984},
        "models": {"llama7b": {"model_id": "meta-llama/Llama-2-7b-hf", "revision": "a" * 40,
            "snapshot": "/cache/models--meta-llama--Llama-2-7b-hf/snapshots/" + "a" * 40,
            "forward_input_ids": list(range(128)), "config": {"vocab_size": 4},
            "expected_ring_bytes": 32}}}


def test_guard_refuses_before_capture_or_runtime_stack(tmp_path):
    with patch.object(service.p, "load_scope", return_value=spec()), patch.dict(os.environ, {}, clear=True), \
         patch.object(service, "capture_sources") as capture:
        with pytest.raises(RuntimeError, match="main-owned guard"):
            service.run("reference", tmp_path / "must-not-exist", tmp_path / "scope.json")
    capture.assert_not_called()


def test_guard_requires_exact_scope_and_checkpoint_root():
    frozen = spec()
    env = {service.GUARD_ENVIRONMENT: service._fingerprint(frozen), "HF_HUB_CACHE": "/cache"}
    with patch.dict(os.environ, env, clear=True):
        service.assert_guard(frozen)
        changed = copy.deepcopy(frozen)
        changed["ports"]["data"] += 1
        with pytest.raises(RuntimeError, match="guard"):
            service.assert_guard(changed)
    with patch.dict(os.environ, {**env, "HF_HUB_CACHE": "/wrong"}, clear=True):
        with pytest.raises(RuntimeError, match="checkpoint cache"):
            service.assert_guard(frozen)


def test_profile_seams_restore_after_exception(tmp_path):
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    before = (public.PORTS, public.load_protocol, pilot.scope.load_protocol, pilot.scope.protocol, pilot.scope.SCHEMA)
    (tmp_path / "protocol.json").write_text(json.dumps(spec()))
    with patch.object(service.p, "load_scope", side_effect=AssertionError("unexpected repeated checkpoint hash")):
        with pytest.raises(RuntimeError, match="test failure"):
            with service.configured(spec()):
                assert public.PORTS == spec()["ports"]
                assert public.frozen_protocol(tmp_path) == spec()
                assert pilot.scope.protocol() == spec()
                changed = copy.deepcopy(spec())
                changed["ports"]["data"] += 1
                (tmp_path / "protocol.json").write_text(json.dumps(changed))
                with pytest.raises(ValueError, match="scope changed"):
                    public.frozen_protocol(tmp_path)
                raise RuntimeError("test failure")
    assert (public.PORTS, public.load_protocol, pilot.scope.load_protocol, pilot.scope.protocol, pilot.scope.SCHEMA) == before


def test_capture_source_selection_is_clone_relative_and_excludes_paper(tmp_path):
    for name in ("djinn/server.py", "OSDI_Evaluation/resubmission_replay/actual_roster/service.py",
                 "OSDI_Evaluation/resubmission_replay/actual_roster/artifacts/secret.py",
                 "OSDI_Paper/Tetx/Sec6.py", ".api.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test")
    names = {str(path.relative_to(tmp_path)) for path in service.source_files(tmp_path)}
    assert names == {"djinn/server.py", "OSDI_Evaluation/resubmission_replay/actual_roster/service.py"}
    assert service.REPO == Path(service.__file__).resolve().parents[3]


def test_source_capture_includes_guard_imports_without_manuscript():
    names = {str(path.relative_to(service.REPO)) for path in service.source_files()}
    assert {"OSDI_Evaluation/resubmission_replay/whitebox_13b_actual/" + name for name in
            ("shared_guard.py", "protocol.py", "support.py")} <= names
    assert "OSDI_Evaluation/resubmission_replay/whitebox_13b/protocol.py" in names
    assert "OSDI_Evaluation/resubmission_replay/model_readiness/readiness.py" in names
    assert not any("OSDI_Paper/" in name for name in names)


def test_p128_inputs_are_tensor_only_and_complete():
    value = spec()["models"]["llama7b"]
    inputs = service.forward_inputs(value, torch)
    assert set(inputs) == {"input_ids", "attention_mask", "position_ids"}
    assert all(torch.is_tensor(t) and t.dtype == torch.long and t.shape == (1, 128) for t in inputs.values())
    assert inputs["input_ids"].tolist() == [list(range(128))]
    assert inputs["attention_mask"].tolist() == [[1] * 128]
    assert inputs["position_ids"].tolist() == [list(range(128))]
    assert service.forward_contract(value)["flag_source"] == "model_config_defaults_verified_at_worker"
    value["forward_input_ids"].pop()
    with pytest.raises(ValueError, match="128-token"):
        service.forward_inputs(value, torch)


@pytest.mark.parametrize("cache,dictionary", [(False, True), (True, False), (False, False)])
def test_effective_model_defaults_are_checked(cache, dictionary):
    model = SimpleNamespace(config=SimpleNamespace(use_cache=cache, use_return_dict=dictionary))
    with pytest.raises(RuntimeError, match="defaults"):
        service._defaults(model)


def test_cache_measurement_uses_actual_tensor_boundary_and_bytes():
    cache = tuple((torch.zeros(1, 2, 128, 4, dtype=torch.float16),
                   torch.ones(1, 2, 128, 4, dtype=torch.float16)) for _ in range(3))
    row = service._cache_observation(cache, torch)
    assert row["cache_length"] == 128 and row["kv_tensor_count"] == 6
    assert row["kv_tensor_bytes"] == 3 * 2 * 1 * 2 * 128 * 4 * 2
    mutant = list(cache)
    mutant[-1] = (torch.zeros(1, 2, 127, 4), mutant[-1][1])
    with pytest.raises(ValueError, match="boundary"):
        service._cache_observation(mutant, torch)
    with pytest.raises(TypeError, match="nonempty"):
        service._cache_observation(None, torch)


async def drive_fixture(tmp_path, fault=None):
    frozen = spec()
    replies, observed, calls = [], [], []
    output = torch.arange(128 * 4, dtype=torch.float32).reshape(1, 128, 4)
    owner = "r9ai-p128-llama7b"
    report = {"requests": [], "fingerprints": {}}

    class Manager:
        async def register_model(self, model):
            calls.append("register")
            return "fingerprint"
        async def execute_model(self, model, inputs, *, hints, return_metrics):
            calls.append("execute")
            assert set(inputs) == {"input_ids", "attention_mask", "position_ids"}
            assert hints == {"use_generate": False, "session_id": owner, "execution_phase": "llm_prefill"}
            assert return_metrics
            if fault != "missing_response":
                replies.append((7, b"raw response"))
            if fault == "duplicate_response":
                replies.append((7, b"second response"))
            returned = output[:, :1, :] if fault == "short_output" else output.half() if fault == "fp16" else output
            return returned, {"session_id": "wrong" if fault == "wrong_owner" else owner}

    async def close(requested):
        calls.append(("close", requested))
        return {"status": "error" if fault == "close_error" else "success", "session_id": requested}

    def observe():
        observed.append(1)
        return {"registrations": {"fingerprint": {"allocation_start": 0,
            "allocation_end": 33 if fault == "wrong_geometry" else 32}}, "sessions": {}}

    def decode(payload):
        assert payload == b"raw response"
        return output, {"session_id": owner}, "success", None

    try:
        row = await service.drive_p128_request(tmp_path, frozen, "llama7b", 0, manager=Manager(),
            model=object(), close_session=close, torch=torch, capture_replies=replies,
            decode_response=decode, observe=observe, report=report)
        return row, report, calls, observed
    except BaseException:
        assert len(report["requests"]) == 1, "failed requests must remain in the report"
        raise


def test_p128_real_driver_complete_output_and_owner_boundary(tmp_path):
    row, report, calls, observed = asyncio.run(drive_fixture(tmp_path))
    assert calls == ["register", "execute", ("close", "r9ai-p128-llama7b")]
    assert len(observed) == 3
    assert row["close_success"] and row["returned_session_id"] == row["owner"]
    assert row["logits_shape"] == [1, 128, 4] and row["logits_dtype"] == "torch.float32"
    assert torch.equal(torch.load(tmp_path / row["logits_file"], weights_only=True),
                       torch.load(tmp_path / row["complete_decoded_response"]["result"]["tensor_file"], weights_only=True))
    assert report["fingerprints"] == {"llama7b": "fingerprint"}


@pytest.mark.parametrize("fault", ["missing_response", "duplicate_response", "short_output", "fp16",
                                    "wrong_owner", "close_error", "wrong_geometry"])
def test_p128_actual_driver_rejects_discriminating_mutations(tmp_path, fault):
    with pytest.raises((RuntimeError, TypeError)):
        asyncio.run(drive_fixture(tmp_path, fault))


def test_cli_refuses_approval_and_unknown_roles_before_launch(tmp_path):
    with pytest.raises(RuntimeError, match="approval"):
        service.main(["reference", "--out", str(tmp_path / "never")])
    with pytest.raises(ValueError, match="unknown"):
        service.run("unplanned", tmp_path / "never", tmp_path / "scope.json")
    assert not (tmp_path / "never").exists()
