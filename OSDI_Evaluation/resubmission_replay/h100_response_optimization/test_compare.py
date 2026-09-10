"""Synthetic metadata/seal controls, never model or GPU qualification evidence."""
from copy import deepcopy
import json

import pytest

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import protocol as af
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import protocol as timing
from . import compare as reader


def specification():
    base = af.small_scope("/synthetic/checkpoint", shared=False, cuts=list(reader.ag.CUTS))
    base.update(profile="actual13b", sequence_length=2048, expected_output_shape=[1, 2048, 32000])
    base["model"].update(model_id="meta-llama/Llama-2-13b-hf",
        revision="5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1", hidden_size=5120,
        intermediate_size=13824, num_attention_heads=40, num_key_value_heads=40,
        vocab_size=32000, seed=None, identity_kind="hf-snapshot")
    ids = [1] + [3] * 2047
    base["inputs"].update(recipient_ids=ids, donor_ids=ids[:-1] + [4],
        attention_mask=[1] * 2048, position_ids=list(range(2048)),
        tokenizer_identity={"model_id": base["model"]["model_id"], "revision": base["model"]["revision"],
                            "files_sha256": {"tokenizer.json": "1" * 64}},
        construction={"kind": "explicit_token_ids", "description": "Synthetic reader fixture; no real tokenizer or model outputs."})
    base["checkpoint_manifest"] = {"config.json": {"size": 500, "sha256": "1" * 64},
                                   "model.safetensors": {"size": 26_000_000_000, "sha256": "2" * 64}}
    caps = dict(text_capacity_bytes=26, data_capacity_bytes=3, stack_capacity_bytes=2,
                worker_host_limit_bytes=64, client_host_limit_bytes=4, device_limit_bytes=38,
                device_headroom_bytes=4, evidence_limit_bytes=32, host_state_capacity_bytes=0.5)
    base["resources"].update({key: int(value * 1024**3) for key, value in caps.items()})
    reference = dict(native_capture="/synthetic/native", native_manifest_sha256="3" * 64,
        base_scope_sha256=reader.fingerprint(base), audit_capture="/synthetic/native_audit", audit_manifest_sha256="4" * 64)
    return timing.make_spec(base, reference, mode="pilot")


def sources(variant):
    root = "/synthetic/source/" + variant
    files = {"djinn/core/coordinator.py": "a" * 64, "djinn/server/server.py": "b" * 64,
             "djinn/server/hybrid_executor.py": "c" * 64,
             reader.READER_PATH: reader.evidence.digest(reader.ag.__file__),
             reader.PRIOR_PATH: reader.evidence.digest(reader.prior.__file__)}
    if variant == "bounded_response":
        files.update({"djinn/core/coordinator.py": "d" * 64, "djinn/server/server.py": "e" * 64,
                      "djinn/wire/response_framing.py": "f" * 64})
    return {"schema": "r9af-source/1", "root": root, "head": "synthetic-" + variant,
            "files": [{"original": root + "/" + key, "file": "executed_source/" + key,
                       "sha256": value, "bytes": 20} for key, value in files.items()],
            "environment": {"torch": "2.8.0+cu128", "transformers": "4.44.2",
                            "cuda_initialized": False, "python": "synthetic Python 3.11"}}


def report(spec, start, duration):
    episodes = []
    for index, (cut, warmup, owner) in enumerate(reader.ag.expected_episodes(spec)):
        beginning = start + index * 1_000_000
        calls = [{"operation": operation, "owner": owner,
                  "start_ns": beginning + i * (duration + 2),
                  "end_ns": beginning + i * (duration + 2) + duration}
                 for i, operation in enumerate(reader.ag.OPERATIONS)]
        calls[-1]["receipt"] = {"status": "success", "session_id": owner}
        episodes.append({"cut_count": cut, "warmup": warmup, "owner": owner,
            "calls": calls, "outputs": {stage: {} for stage in reader.ag.STAGES}, "states": {},
            "start_ns": beginning, "close_completed_ns": calls[-1]["end_ns"],
            "durable_after_close_ns": beginning + 100_000, "completed": True})
    return {"schema": "r9ag-client-report/1", "arm": "djinn", "spec": spec,
            "scope_sha256": reader.fingerprint(spec), "completed": True, "episodes": episodes,
            "qualification": {"controls": [] if spec["mode"] == "pilot" else [{"cut_count": cut} for cut in reader.ag.CUTS]}}


def audit_metadata(value, capture):
    spec = value["spec"]
    reduction = {"schema": "r9ag-reduction/1", "arm": "djinn", "mode": spec["mode"],
        "accepted": True, "capture_custody_qualified": True, "common_endpoint_qualified": True,
        "actual13b_qualified": True, "statistical_significance": False,
        "scope_sha256": reader.fingerprint(spec), "base_scope_sha256": reader.fingerprint(spec["base_scope"]),
        "checks": [{"name": name, "passed": True, "detail": None} for name in reader.expected_checks(spec["mode"])],
        "episodes": [{"cut_count": row["cut_count"], "warmup": row["warmup"], **reader.ag.episode_clocks(row)}
                     for row in value["episodes"]]}
    done = {"accepted": True, "source_unchanged": True, "gpu_executed": False, "failure": None,
            "arm": "djinn", "mode": spec["mode"], "capture": capture,
            "capture_manifest_sha256": "9" * 64, "scope_sha256": reader.fingerprint(spec),
            "reader_sha256": reader.evidence.digest(reader.ag.__file__)}
    return done, reduction


def fixture():
    spec = specification()
    records = []
    # These four durations make ratio-of-means and mean-of-ratios distinct.
    for index, (label, variant, duration) in enumerate(zip(reader.ORDER, reader.VARIANTS, (1000, 500, 600, 2000))):
        source = sources(variant)
        value = report(deepcopy(spec), 100_000_000 + index * 100_000_000, duration)
        done, reduced = audit_metadata(value, "/synthetic/" + label)
        qualify_spec = deepcopy(spec)
        qualify_spec.update(mode="qualify", warmup_cuts=[])
        qreport = report(qualify_spec, 1_000_000, 1000)
        qdone, qreduced = audit_metadata(qreport, "/synthetic/qualify_" + variant)
        qsource = sources(variant)
        gate = {"schema": "r9ag-pilot-admission/1", "accepted": True, "arm": "djinn", "mode": "qualify",
            "base_scope_sha256": reader.fingerprint(spec["base_scope"]),
            "qualification_spec_sha256": reader.fingerprint(qualify_spec),
            "qualification_capture": qdone["capture"], "qualification_manifest_sha256": qdone["capture_manifest_sha256"],
            "sources": [{"original": row["original"], "sha256": row["sha256"]} for row in qsource["files"]]}
        records.append({"label": label, "completion": done, "reduction": reduced, "report": value,
            "source": source, "device": {"name": "NVIDIA H100 80GB HBM3", "uuid": "GPU-synthetic",
                "mig": "Disabled", "driver": "synthetic-driver", "memory_total_mib": 81559},
            "qualification": {"audit": "/synthetic/qualify_" + variant + "_audit",
                "completion": qdone, "reduction": qreduced, "report": qreport, "source": qsource, "admission": gate}})
    return records


def test_descriptive_comparison_exact_pairs_means_all_operations_and_warmup_exclusion():
    result = reader.reduce_records(fixture())
    assert result["accepted"] and not result["statistical_significance"]
    assert result["order"] == ["A1", "B1", "B2", "A2"]
    assert [row["cut_count"] for row in result["cells"]] == [1, 10, 20, 30, 39]
    assert set(result["warmup"]) == set(reader.ORDER)
    assert all(row["warmup"] for row in result["warmup"].values())
    for cell in result["cells"]:
        assert not any(row["warmup"] for row in cell["original"] + cell["candidate"])
        assert set(cell["operation_ms"]) == set(reader.ag.OPERATIONS)
        for operation in cell["operation_ms"].values():
            assert operation["original"] == [0.001, 0.002]
            assert operation["candidate"] == [0.0005, 0.0006]
            assert operation["B1_over_A1"] == pytest.approx(0.5)
            assert operation["B2_over_A2"] == pytest.approx(0.3)
            assert operation["original_mean"] == pytest.approx(0.0015)
            assert operation["candidate_mean"] == pytest.approx(0.00055)
            assert operation["candidate_over_original_ratio_of_means"] == pytest.approx(11 / 30)
            assert operation["candidate_over_original_mean_of_pair_ratios"] == pytest.approx(0.4)
    assert result["source_difference"] == {"changed": sorted(reader.CHANGED), "added": sorted(reader.ADDED), "removed": []}


def test_both_frozen_ag_gate_matrices_have_74_unique_checks():
    for mode in ("qualify", "pilot"):
        names = reader.expected_checks(mode)
        assert len(names) == len(set(names)) == 74
        assert names[-1] == "capture_custody"


def test_absolute_worktree_paths_are_normalized_but_extra_runtime_is_not_ignored():
    records = fixture()
    source = records[-1]["source"]
    old = source["root"]
    source["root"] = "/a/different/original-worktree"
    for row in source["files"]:
        row["original"] = source["root"] + row["original"][len(old):]
    assert reader.reduce_records(records)["accepted"]


@pytest.mark.parametrize("mutation", [
    lambda r: r[0]["completion"].update(arm="retained"),
    lambda r: r[0]["report"].update(arm="recompute"),
    lambda r: r[0]["report"]["episodes"].pop(),
    lambda r: r[0]["report"]["episodes"].pop(0),
    lambda r: r[0]["report"]["episodes"].reverse(),
    lambda r: r.reverse(),
    lambda r: r[1]["report"]["episodes"][0].update(start_ns=r[0]["report"]["episodes"][0]["start_ns"]),
    lambda r: r[0]["reduction"]["episodes"][1].update(episode_ms=10),
    lambda r: r[0]["reduction"]["episodes"][1]["operation_ms"].update(identity=10),
    lambda r: r[0]["report"].update(diagnostic_instrumented=True),
    lambda r: r[0]["report"]["episodes"][1]["states"].update(observed=True),
    lambda r: r[0]["reduction"]["checks"][0].update(passed=False),
    lambda r: r[0]["reduction"]["checks"][0].update(name="weakened_gate"),
    lambda r: r[0]["reduction"].update(capture_custody_qualified=False),
    lambda r: r[0]["completion"].update(reader_sha256="0" * 64),
    lambda r: r[1]["source"]["environment"].update(python="other interpreter"),
    lambda r: r[1]["device"].update(uuid="different-GPU"),
    lambda r: r[1]["device"].update(mig="Enabled"),
    lambda r: r[1]["qualification"]["completion"].update(accepted=False),
    lambda r: r[1]["qualification"]["admission"]["sources"].pop(),
    lambda r: r[1]["qualification"]["admission"].update(qualification_manifest_sha256="0" * 64),
    lambda r: r[1]["qualification"]["reduction"]["checks"][-1].update(passed=False),
    lambda r: r[2]["qualification"].update(audit="/synthetic/another-qualification"),
])
def test_missing_cut_warmup_arm_gate_order_identity_or_custody_refuses(mutation):
    records = fixture()
    mutation(records)
    with pytest.raises((ValueError, KeyError)):
        reader.reduce_records(records)


def _change_source(record, name, digest):
    for row in record["source"]["files"]:
        if row["file"] == "executed_source/" + name:
            row["sha256"] = digest


def test_candidate_cannot_change_an_unqualified_allowed_file():
    records = fixture()
    _change_source(records[1], "djinn/core/coordinator.py", "0" * 64)
    with pytest.raises(ValueError, match="qualified source inventory"):
        reader.reduce_records(records)


def test_additional_qualified_global_runtime_change_still_refuses_comparison():
    records = fixture()
    for record in records[1:3]:
        _change_source(record, "djinn/server/hybrid_executor.py", "0" * 64)
        source = record["qualification"]["source"]
        for row in source["files"]:
            if row["file"].endswith("/hybrid_executor.py"):
                row["sha256"] = "0" * 64
        record["qualification"]["admission"]["sources"] = [
            {"original": row["original"], "sha256": row["sha256"]} for row in source["files"]]
    with pytest.raises(ValueError, match="cross-variant source changes"):
        reader.reduce_records(records)


def test_extra_qualified_python_file_cannot_hide_outside_djinn_filter():
    records = fixture()
    for record in records[1:3]:
        for source in (record["source"], record["qualification"]["source"]):
            name = "OSDI_Evaluation/resubmission_replay/unrelated.py"
            source["files"].append({"original": source["root"] + "/" + name,
                "file": "executed_source/" + name, "sha256": "7" * 64, "bytes": 20})
        record["qualification"]["admission"]["sources"] = [
            {"original": row["original"], "sha256": row["sha256"]}
            for row in record["qualification"]["source"]["files"]]
    with pytest.raises(ValueError, match="cross-variant source changes"):
        reader.reduce_records(records)


@pytest.mark.parametrize("original,candidate", [([1, 0], [1, 2]), ([1, 2], [1, float("nan")]),
    ([1, 2], [1, float("inf")]), ([True, 2], [1, 2]), ([1], [1, 2])])
def test_invalid_observations_never_produce_ratios(original, candidate):
    with pytest.raises(ValueError):
        reader.metric(original, candidate)


@pytest.mark.parametrize("mutation", ["bytes", "extra_file", "resealed_capture"])
def test_loader_rejects_mutated_or_replaced_sealed_capture(tmp_path, mutation):
    record = fixture()[0]
    capture, audit = tmp_path / "capture", tmp_path / "audit"
    capture.mkdir()
    audit.mkdir()
    output = capture / "synthetic_output.pt"
    output.write_bytes(b"synthetic seal fixture; not a tensor")
    reader.evidence.seal(capture)
    done = record["completion"]
    done["capture"] = str(capture)
    done["capture_manifest_sha256"] = reader.evidence.digest(capture / "manifest.json")
    (audit / "completion.json").write_text(json.dumps(done))
    (audit / "reduction.json").write_text(json.dumps(record["reduction"]))
    reader.evidence.seal(audit)
    if mutation == "extra_file":
        (capture / "extra.txt").write_text("unsealed extra")
    else:
        output.write_bytes(b"modified fixture output")
        if mutation == "resealed_capture":
            (capture / "manifest.json").unlink()
            reader.evidence.seal(capture)
    with pytest.raises(ValueError, match="artifact drift|complete capture|manifest mutated"):
        reader._load_audit(audit, "pilot", set())


def test_loader_rejects_mutated_audit_before_trusting_acceptance(tmp_path):
    (tmp_path / "completion.json").write_text('{"accepted":false}')
    reader.evidence.seal(tmp_path)
    (tmp_path / "completion.json").write_text('{"accepted":true}')
    with pytest.raises(ValueError, match="artifact drift"):
        reader._load_audit(tmp_path, "pilot", set())
