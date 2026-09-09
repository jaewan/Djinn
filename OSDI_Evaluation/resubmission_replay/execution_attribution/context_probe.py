"""Bounded same-model import/context discriminator, not a service benchmark.

R9-AC already rejected a large decode-body-specific explanation. This new
experiment asks whether the remaining standalone/worker gap is reproduced by
import-time frontend wrapping or by inference versus no-grad context alone.
It does not start a server, change runtime files, or establish their full cost.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
import traceback

from OSDI_Evaluation.resubmission_continuation.evidence import (
    REPO, digest, seal, snapshot, write_json,
)
from OSDI_Evaluation.resubmission_replay.switching_compare import contract


def protocol():
    return {
        "schema": "r9ae-import-context/1",
        "model": deepcopy(contract.MODELS["A"]), "input_ids": list(contract.INPUT_IDS),
        "generated_tokens": 50, "dtype": "float16", "attention": "eager",
        "requires_grad": True, "same_model_and_stream": True,
        "native_repeats": 2, "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0, "publication_timing": False,
        "cpu_output_shape": [1, 1, 50257],
        "observed_device_peak_limit_bytes": 4 * 1024**3,
        "observed_process_peak_limit_bytes": 8 * 1024**3,
        "stages": [
            {"name": name, "visits": [
                {"phase": "warmup" if i < 2 else "observation", "mode": mode,
                 "factories": factories}
                for i, (mode, factories) in enumerate(visits)]}
            for name, visits in (
                ("before_djinn_import", [(m, "native") for m in
                    ("no_grad", "inference", "no_grad", "inference", "inference", "no_grad")]),
                ("after_djinn_import", [(m, "wrapped") for m in
                    ("no_grad", "inference", "no_grad", "inference", "inference", "no_grad")]),
                ("factory_crossover", [("no_grad", f) for f in
                    ("wrapped", "restored_original", "wrapped", "restored_original",
                     "restored_original", "wrapped")]),
            )],
        "interpretation": "Diagnostic only. Import contrast is ordered/irreversible; paired context and factory controls are within one loaded model. Not the complete worker context or a causal RPC measurement.",
    }


@contextmanager
def original_factories(torch, interceptor, enabled):
    """Reversible test-only substitution; do not unwrap/reinitialize Djinn."""
    originals = dict(interceptor._original_functions)
    saved = {name: getattr(torch, name) for name in originals}
    if not originals or any(saved[n] is originals[n] for n in originals):
        raise RuntimeError("expected installed frontend factories")
    try:
        if enabled:
            for name, function in originals.items():
                setattr(torch, name, function)
        yield {"count": len(originals), "all_original": all(
            getattr(torch, n) is f for n, f in originals.items()),
            "all_installed_wrappers": all(getattr(torch, n) is f for n, f in saved.items())}
    finally:
        for name, function in saved.items():
            setattr(torch, name, function)


def source_boundary(out):
    entries = json.loads((out / "source_manifest.json").read_text())["files"]
    drift = [e["original"] for e in entries if digest(e["original"]) != e["sha256"]]
    return {"checked": len(entries), "drift": drift, "unchanged": not drift}


def reduce_report(spec, report, load):
    """Reconstruct full output/visit controls, never accept a producer PASS."""
    import torch
    checks, errors = {}, {}
    def check(name, fn):
        try:
            checks[name] = bool(fn())
        except Exception as exc:
            checks[name], errors[name] = False, repr(exc)
    def value(name):
        tensor = load(name)
        if not (torch.is_tensor(tensor) and list(tensor.shape) == [1, 1, 50257]
                and tensor.dtype == torch.float32 and tensor.device.type == "cpu"
                and torch.isfinite(tensor).all().item()):
            raise ValueError("complete finite normalized logits required")
        return tensor
    expected = [(stage["name"], row) for stage in protocol()["stages"] for row in stage["visits"]]
    rows = report.get("visits", [])
    check("scope", lambda: spec == protocol() and report["schema"] == spec["schema"])
    check("finished", lambda: report["completed"] is True and report["failure"] is None)
    check("source", lambda: report["source_boundary"]["unchanged"] is True
          and report["source_boundary"]["checked"] > 0 and report["source_boundary"]["drift"] == [])
    check("reference_repeat", lambda: len(report["references"]) == 2
          and report["references"][0]["ids"] == report["references"][1]["ids"]
          and len(report["references"][0]["ids"]) == 50
          and torch.equal(value(report["references"][0]["logits_file"]),
                          value(report["references"][1]["logits_file"])))
    check("complete_history", lambda: len(rows) == len(expected) == 18)
    # Added after the first sealed diagnostic: the original reducer checked
    # each interval but could not reject an overlapping serialized history.
    # Keep that capture/source intact; independently re-reduce it with this
    # stricter evidence check, without changing numerical or timing outcomes.
    check("serialized_history_and_token_types", lambda: len(rows) == 18
          and all(a["cpu_output_ns"] < b["start_ns"] for a, b in zip(rows, rows[1:]))
          and all(len(r["ids"]) == 50 and all(type(v) is int and 0 <= v < 50257 for v in r["ids"])
                  for r in rows + report["references"])
          and len({r["factory_observation"]["count"] for r in rows[6:]}) == 1)
    check("identity", lambda: report["loaded_revision"] == spec["model"]["revision"]
          and report["cuda_initialized_before_loading"] is False
          and report["djinn_imported_initially"] is False
          and report["model_bindings_unchanged"] is True
          and report["factory_bindings_restored"] is True)
    check("resource_limits", lambda: 0 < report["cuda_peak_allocated_bytes"] <= spec["observed_device_peak_limit_bytes"]
          and 0 < report["process_peak_bytes"] <= spec["observed_process_peak_limit_bytes"])
    for index, (stage, expected_row) in enumerate(expected):
        def valid(i=index, s=stage, e=expected_row):
            row = rows[i]
            return (row["stage"] == s and all(row[k] == v for k, v in e.items())
                and row["forward_count"] == 50 and row["grad_enabled"] is False
                and row["inference_mode"] is (e["mode"] == "inference")
                and row["model_instance"] == rows[0]["model_instance"]
                and row["stream"] == rows[0]["stream"]
                and row["requires_grad_count"] == row["parameter_count"] == 148
                and row["start_ns"] < row["submitted_ns"] <= row["complete_ns"] < row["cpu_output_ns"]
                and row["ids"] == report["references"][0]["ids"]
                and torch.equal(value(row["logits_file"]), value(report["references"][0]["logits_file"]))
                and (row["factory_observation"] is None if e["factories"] == "native" else
                     (row["factory_observation"]["count"] > 0
                      and row["factory_observation"]["all_original"] is (e["factories"] == "restored_original")
                      and row["factory_observation"]["all_installed_wrappers"] is (e["factories"] == "wrapped"))))
        check(f"visit_{index}", valid)
    return {"accepted": all(checks.values()), "checks": checks, "errors": errors,
            "pass": sum(checks.values()), "fail": sum(not x for x in checks.values())}


def acquire(out):
    if "djinn" in sys.modules:
        raise RuntimeError("fresh process without prior Djinn import required")
    import torch
    import transformers
    from transformers.models.gpt2 import modeling_gpt2
    from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized before prospective capture")
    spec = protocol()
    sources = [Path(__file__), Path(__file__).with_name("test_r9ae_context_probe.py"),
               Path(baseline.__file__), Path(contract.__file__),
               Path(modeling_gpt2.__file__),
               Path(transformers.__file__).parent / "generation/utils.py",
               Path(transformers.__file__).parent / "pytorch_utils.py",
               Path(transformers.__file__).parent / "activations.py",
               Path(torch.__file__).parent / "autograd/grad_mode.py"]
    sources += list((REPO / "djinn").rglob("*.py"))
    snapshot(out, extra=sources)
    write_json(out / "protocol.json", spec)
    report = {"schema": spec["schema"], "completed": False, "failure": None,
              "visits": [], "references": [], "djinn_imported_initially": False,
              "cuda_initialized_before_loading": False, "torch": torch.__version__,
              "transformers": transformers.__version__, "invocation": sys.argv,
              "initial_load_average": list(os.getloadavg())}
    try:
        torch.set_num_threads(1)
        model = baseline._load(spec["model"], torch.float16).cuda()
        report["loaded_revision"] = model.config._commit_hash
        model.eval().requires_grad_(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        ids = torch.tensor([spec["input_ids"]], dtype=torch.int64, device="cuda")
        stream.wait_stream(torch.cuda.current_stream())
        signature = [(n, id(p), p.data_ptr(), list(p.shape), list(p.stride())) for n, p in model.named_parameters()]
        interceptor, installed = None, None
        for stage in spec["stages"]:
            if stage["name"] == "after_djinn_import":
                import djinn  # The deliberately ordered, irreversible treatment.
                from djinn.frontend.core.factory_interceptor import get_factory_interceptor
                interceptor = get_factory_interceptor()
                installed = {n: getattr(torch, n) for n in interceptor._original_functions}
            for desired in stage["visits"]:
                from contextlib import nullcontext
                factory = (nullcontext(None) if interceptor is None else original_factories(
                    torch, interceptor, desired["factories"] == "restored_original"))
                context = torch.inference_mode if desired["mode"] == "inference" else torch.no_grad
                row = {"stage": stage["name"], **desired, "model_instance": id(model),
                       "parameter_count": len(signature), "requires_grad_count": sum(p.requires_grad for p in model.parameters()),
                       "stream": int(stream.cuda_stream), "forward_count": 0}
                report["visits"].append(row)
                def count_forward(module, args, kwargs):
                    row["forward_count"] += 1
                    if row["forward_count"] == 1:
                        row.update(grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled())
                hook = model.register_forward_pre_hook(count_forward, with_kwargs=True)
                try:
                    with torch.cuda.stream(stream), context(), factory as observation:
                        row["factory_observation"] = observation
                        stream.synchronize()
                        row["start_ns"] = time.monotonic_ns()
                        output = baseline.ordinary_greedy.__wrapped__(model, ids, count=50)
                        row["submitted_ns"] = time.monotonic_ns()
                        stream.synchronize()
                        row["complete_ns"] = time.monotonic_ns()
                        row["ids"] = output.ids.cpu().flatten().tolist()
                        result = output.logits.float().cpu()
                        row["cpu_output_ns"] = time.monotonic_ns()
                        output.close()
                    name = f"logits_{len(report['visits']) - 1}.pt"
                    torch.save(result, out / name)
                    row["logits_file"] = name
                    del result, output
                finally:
                    hook.remove()
        for index in range(2):
            with torch.cuda.stream(stream):
                reference_ids, reference_logits = baseline.independent_hf_reference(model, ids)
            name = f"reference_{index}.pt"
            torch.save(reference_logits, out / name)
            report["references"].append({"ids": reference_ids.flatten().tolist(), "logits_file": name})
        report["model_bindings_unchanged"] = signature == [(n, id(p), p.data_ptr(), list(p.shape), list(p.stride())) for n, p in model.named_parameters()]
        report["factory_bindings_restored"] = bool(installed) and all(getattr(torch, n) is f for n, f in installed.items())
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["process_peak_bytes"] = baseline.process_memory()["peak_rss_bytes"]
        report["completed"] = True
    except BaseException as exc:
        report["failure"] = {"error": repr(exc), "traceback": traceback.format_exc()}
    finally:
        report["source_boundary"] = source_boundary(out)
        write_json(out / "result.json", report)
        reduction = reduce_report(spec, report, lambda p: torch.load(out / p, map_location="cpu", weights_only=True))
        write_json(out / "reduction.json", reduction)
        seal(out)
    print(json.dumps({"capture": str(out), **reduction}), flush=True)
    return 0 if reduction["accepted"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"protocol": protocol(), "gpu_executed": False, "qualified": False}))
        return 0
    if not args.i_have_gpu_approval or args.out is None:
        parser.error("explicit GPU authorization, fresh output and external strict guard required")
    return acquire(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
