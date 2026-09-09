"""Current-code endpoint qualification and discriminator tests; no GPU use."""
import copy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

from common_endpoint import ARCHITECTURES, CUT_COUNTS, SEEDS, acquire_case
from endpoint_reduce import reduce_report
from OSDI_Evaluation.resubmission_continuation.fixtures import tiny_model


@pytest.fixture(scope="module")
def captured():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    report = {"schema": "original-whitebox-endpoint/1", "completed": True,
              "performance_comparison": False, "original_checkpoint_qualified": False,
              "public_path_qualified": False, "physical_reclamation_qualified": False,
              "environment": {"transformers": "4.44.2", "dtype": "float32", "device": "cpu", "cuda_initialized": False},
              "expected_cases": [], "rows": []}
    payloads = {}
    try:
        for arch in ARCHITECTURES:
            for seed in SEEDS:
                model = tiny_model(arch, seed)
                for count in CUT_COUNTS:
                    row, payload = acquire_case(model, seed, count)
                    report["rows"].append(row)
                    report["expected_cases"].append(row["case_id"])
                    payloads[row["case_id"]] = payload
        yield report, payloads
    finally:
        torch.set_num_threads(threads)


def test_current_runtime_and_independent_worker_reach_same_final_logits(captured):
    report, payloads = captured
    result = reduce_report(report, lambda row: payloads[row["case_id"]])
    assert result["qualified"], result
    assert len(result["rows"]) == 18


@pytest.mark.parametrize("mutation", [
    "empty", "missing", "duplicate", "exception", "promote_public", "promote_performance",
    "wrong_dtype", "wrong_cut", "wrong_shape", "empty_output", "nan", "wrong_output",
    "wrong_patched_output", "patch_no_effect", "drop_head", "prefix_only", "transfer_only",
    "recompute_labeled_suffix", "leaked_backing", "unrecorded_input", "missing_tensor",
])
def test_reducer_rejects_named_evidence_mutations(captured, mutation):
    base, original_payloads = captured
    report = copy.deepcopy(base)
    payloads = {key: dict(value) for key, value in original_payloads.items()}
    row = report["rows"][0]
    p = payloads[row["case_id"]]
    if mutation == "empty": report["rows"] = []
    elif mutation == "missing": report["rows"].pop()
    elif mutation == "duplicate": report["rows"][-1] = copy.deepcopy(row)
    elif mutation == "exception": report["error"] = "interrupted"
    elif mutation == "promote_public": report["public_path_qualified"] = True
    elif mutation == "promote_performance": report["performance_comparison"] = True
    elif mutation == "wrong_dtype": p["resume_identity"] = p["resume_identity"].double()
    elif mutation == "wrong_cut": row["cut_zero_based"] += 1
    elif mutation == "wrong_shape": p["resume_identity"] = p["resume_identity"][:, -1:, :]
    elif mutation == "empty_output": p["resume_identity"] = torch.empty(0)
    elif mutation == "nan": p["resume_identity"] = p["resume_identity"] * float("nan")
    elif mutation == "wrong_output": p["resume_identity"] = p["resume_identity"] + 1
    elif mutation == "wrong_patched_output": p["resume_patch"] = p["native"].clone()
    elif mutation == "patch_no_effect":
        for name in ("native_patch", "resume_patch", "retained_patch"):
            p[name] = p["native"].clone()
    elif mutation == "drop_head": row["visits"]["resume_identity"].remove("lm_head")
    elif mutation == "prefix_only": row["visits"]["native"] = ["block:0"]
    elif mutation == "transfer_only": row["visits"]["retained_identity"] = []
    elif mutation == "recompute_labeled_suffix": row["visits"]["resume_identity"] = row["visits"]["native"]
    elif mutation == "leaked_backing": row["cleanup"]["store_entries"] = 1
    elif mutation == "unrecorded_input": row["input_ids"][0] += 1
    elif mutation == "missing_tensor": p.pop("capture")
    else: raise AssertionError(mutation)
    assert not reduce_report(report, lambda item: payloads[item["case_id"]])["qualified"]


def test_production_suffix_missing_llama_norm_does_not_pass(captured):
    from djinn.server.continuation_executor import SuffixAdapter
    report, payloads = captured
    report = copy.deepcopy(report)
    payloads = dict(payloads)
    original_suffix = SuffixAdapter.suffix
    model = tiny_model("llama", 7)

    def missing_norm(adapter, *args, **kwargs):
        # Only Djinn's suffix is changed. Full-forward reference and retained
        # worker still execute the real final norm. No shared-mutant oracle.
        with patch.object(model.model.norm, "forward", lambda value: value):
            return original_suffix(adapter, *args, **kwargs)

    with patch.object(SuffixAdapter, "suffix", missing_norm):
        row, payload = acquire_case(model, 7, 3)
    report["rows"] = [row if r["case_id"] == row["case_id"] else r for r in report["rows"]]
    payloads[row["case_id"]] = payload
    result = reduce_report(report, lambda item: payloads[item["case_id"]])
    failed = next(r for r in result["rows"] if r["case_id"] == row["case_id"])
    assert not result["qualified"]
    assert failed["checks"]["identity_capture"]
    assert failed["checks"]["identity_retained_identity"]
    assert not failed["checks"]["identity_resume_identity"]


@pytest.mark.parametrize("cut", [0, 4, -1, 40, True, 1.0])
def test_count_semantics_refuse_outside_tiny_closure(cut):
    with pytest.raises(ValueError, match="cut count"):
        acquire_case(tiny_model("gpt2", 7), 7, cut)


@pytest.mark.parametrize("mutation", ["none", "live_changed", "live_missing", "copy_changed", "empty"])
def test_source_boundary_check_discriminates(tmp_path, mutation):
    from source_boundary import check
    from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, write_json
    source = tmp_path / "source.py"
    source.write_text("x = 1\n")
    capture = tmp_path / "capture"
    capture.mkdir()
    target = capture / "source.py"
    target.write_bytes(source.read_bytes())
    entries = [{"original": str(source), "file": "source.py", "sha256": digest(source)}]
    write_json(capture / "source_manifest.json", {"files": [] if mutation == "empty" else entries})
    seal(capture)
    if mutation == "live_changed": source.write_text("x = 2\n")
    elif mutation == "live_missing": source.unlink()
    elif mutation == "copy_changed": target.write_text("x = 2\n")
    if mutation == "copy_changed":
        with pytest.raises(ValueError, match="artifact drift"):
            check(capture)
    else:
        assert check(capture)["qualified"] is (mutation == "none")
