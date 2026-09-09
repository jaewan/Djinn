"""Main-owned CPU integration/capture; explicitly not an actual13B launcher."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from OSDI_Evaluation.resubmission_continuation import evidence
from OSDI_Evaluation.resubmission_replay.whitebox_13b import prepare, protocol

HERE = Path(__file__).resolve().parent


def cpu_environment():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("CPU integration requires CUDA_VISIBLE_DEVICES='' and Python -B")


def model_from_scope(scope):
    """Construct only the declared small random model, never checkpoint values."""
    protocol.validate_tiny(scope)
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU fixture cannot follow initialized CUDA")
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("frozen random fixture requires FP32 default dtype before construction")
    geometry = scope["model"]
    torch.set_num_threads(1)
    config = LlamaConfig(vocab_size=geometry["vocab_size"], hidden_size=geometry["hidden_size"],
        intermediate_size=geometry["intermediate_size"], num_hidden_layers=geometry["layers"],
        num_attention_heads=geometry["num_attention_heads"], num_key_value_heads=geometry["num_key_value_heads"],
        pretraining_tp=1, max_position_embeddings=2048, attention_dropout=0.0,
        use_cache=False, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(geometry["seed"])
        model = LlamaForCausalLM(config).eval()
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("unexpected default device while constructing tiny fixture")
    return model


def source_files():
    # Capturing source imports these CPU definitions, not weights or a worker.
    import torch
    import transformers
    lib = Path(transformers.__file__).parent
    return (list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
        + list((evidence.REPO / "djinn").rglob("*.py"))
        + list((lib / "models/llama").glob("*.py"))
        + [lib / name for name in ("modeling_utils.py", "modeling_attn_mask_utils.py",
                                   "modeling_outputs.py", "cache_utils.py", "activations.py")]
        + [Path(torch.__file__).parent / "autograd/grad_mode.py",
           HERE.parent / "model_readiness/WHITEBOX13B_WORK_ORDER_20260909.md",
           HERE.parent / "original_axes/common_endpoint.py"])


def boundary(out):
    sources = prepare.read_json(out / "source_manifest.json")["files"]
    rows = []
    for source in sources:
        row = {"original": source["original"], "captured_sha256": source["sha256"],
               "live_sha256": None, "error": None}
        try:
            row["live_sha256"] = evidence.digest(source["original"])
        except (OSError, ValueError) as exc:
            row["error"] = repr(exc)
        rows.append(row)
    return {"unchanged": bool(rows) and all(r["captured_sha256"] == r["live_sha256"] for r in rows),
            "files": rows}


def run_focused_tests(out):
    tests = sorted(str(path) for path in HERE.glob("test_whitebox13b_*.py"))
    tests.append(str(HERE.parent / "execution_attribution/test_r9ae_context_probe.py"))
    if len(tests) < 5:
        raise RuntimeError("parallel implementation test files are not all present")
    argv = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--import-mode=importlib", "--junitxml=" + str(out / "junit.xml"), *tests]
    with (out / "pytest.log").open("x") as log:
        result = subprocess.run(argv, cwd=evidence.REPO, env=dict(os.environ,
            CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"), stdout=log, stderr=subprocess.STDOUT,
            timeout=600)
    suites = ET.parse(out / "junit.xml").getroot()
    cases = list(suites.iter("testcase"))
    failures = sum(c.find("failure") is not None or c.find("error") is not None for c in cases)
    skips = sum(c.find("skipped") is not None for c in cases)
    summary = {"argv": argv, "returncode": result.returncode, "junit_testcase_records": len(cases),
               "failed_records": failures, "skipped_records": skips,
               "accepted": result.returncode == 0 and bool(cases) and failures == skips == 0,
               "count_note": "JUnit includes subtest reports; consult complete pytest.log for primary/subtest split."}
    evidence.write_json(out / "tests.json", summary)
    return summary


def rereduce_context(capture):
    """Read the sealed earlier acquisition with the strengthened current checker.

    Its saved verdict and executed source are never changed. This CPU operation
    is separate from acquiring new GPU observations.
    """
    import torch
    from OSDI_Evaluation.resubmission_replay.execution_attribution import context_probe
    capture = Path(capture).resolve()
    evidence.verify(capture)
    spec = prepare.read_json(capture / "protocol.json")
    report = prepare.read_json(capture / "result.json")
    def load(name):
        path = (capture / name).resolve()
        if path.parent != capture or path.suffix != ".pt":
            raise ValueError("context tensor outside sealed capture")
        return torch.load(path, map_location="cpu", weights_only=True)
    result = context_probe.reduce_report(spec, report, load)
    return {"schema": "r9ae-context-rereduction/1", "capture": str(capture),
        "original_manifest_sha256": evidence.digest(capture / "manifest.json"),
        "original_reduction_sha256": evidence.digest(capture / "reduction.json"),
        "current_reducer_sha256": evidence.digest(context_probe.__file__),
        "original_capture_modified": False, "new_gpu_execution": False,
        "result": result}


def run(out, *, tests=False, context_capture=None):
    cpu_environment()
    out = Path(out).resolve()
    scope = protocol.tiny_protocol()
    protocol.validate_tiny(scope)
    sources = source_files()
    sources += [HERE.parent / "execution_attribution/context_probe.py",
                HERE.parent / "execution_attribution/test_r9ae_context_probe.py",
                HERE.parent / "switching_compare/baseline.py",
                HERE.parent / "switching_compare/contract.py"]
    evidence.snapshot(out, extra=sources)
    summary = {"schema": "whitebox13b-cpu-integration/1", "accepted": False,
        "actual_model_qualified": False, "public_path_qualified": False,
        "physical_reclamation_qualified": False, "performance_comparison": False,
        "tests_requested": tests, "failure": None}
    try:
        evidence.write_json(out / "scope.json", scope)
        actual = protocol.actual_protocol()
        evidence.write_json(out / "actual_scope_unresolved.json", actual)
        actual_status = prepare.assess(actual)
        evidence.write_json(out / "actual_preparation.json", actual_status)
        if actual_status["status"] != "NOT_LAUNCHABLE" or actual_status["prerequisites_validated"]:
            raise RuntimeError("unresolved actual13B prerequisites unexpectedly passed")
        from OSDI_Evaluation.resubmission_replay.whitebox_13b.acquire import run_component
        from OSDI_Evaluation.resubmission_replay.whitebox_13b.reduce import reduce_report
        import torch
        model = model_from_scope(scope)
        report = run_component(scope, model, out)
        if report["scope"] != scope:
            raise RuntimeError("acquisition changed the prospective scope")
        result = reduce_report(report, lambda metadata: torch.load(
            out / metadata["tensor_file"], map_location="cpu", weights_only=True))
        evidence.write_json(out / "reduction.json", result)
        summary.update(component_completed=report["completed"], reduction=result,
                       actual_status=actual_status["status"], cuda_initialized=torch.cuda.is_initialized())
        if tests:
            summary["tests"] = run_focused_tests(out)
        if context_capture is not None:
            context_result = rereduce_context(context_capture)
            evidence.write_json(out / "context_rereduction.json", context_result)
            summary["context_rereduction_accepted"] = context_result["result"]["accepted"]
        summary["accepted"] = (report["completed"] and result["qualified"]
            and not torch.cuda.is_initialized() and (not tests or summary["tests"]["accepted"])
            and (context_capture is None or summary["context_rereduction_accepted"]))
    except BaseException as exc:
        summary["failure"] = {"error": repr(exc), "traceback": traceback.format_exc()}
    finally:
        observed_boundary = boundary(out)
        evidence.write_json(out / "source_boundary.json", observed_boundary)
        summary["source_unchanged"] = observed_boundary["unchanged"]
        summary["accepted"] = summary["accepted"] and observed_boundary["unchanged"]
        evidence.write_json(out / "summary.json", summary)
        evidence.seal(out)
    print(json.dumps({"capture": str(out), "accepted": summary["accepted"],
        "actual_model_qualified": False, "failure": summary["failure"]}), flush=True)
    return 0 if summary["accepted"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tests", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--context-capture", type=Path,
                        help="optional read-only re-reduction of the sealed R9-AE GPU diagnostic")
    args = parser.parse_args(argv)
    cpu_environment()
    if args.dry_run:
        print(json.dumps({"scope": protocol.tiny_protocol(), "actual": prepare.assess(protocol.actual_protocol()),
                          "model_values_loaded": False, "gpu_executed": False, "output_created": False}))
        return 0
    if args.out is None:
        parser.error("fresh --out required")
    return run(args.out, tests=args.tests, context_capture=args.context_capture)


if __name__ == "__main__":
    raise SystemExit(main())
