"""Small original-whitebox replay gate, not a benchmark or public-path test.

Exercise the current production continuation/store against an independent full
forward and an independently implemented retained worker. Every compared result
is the complete model logits, including final normalization/projection/head.
Three-layer random fixtures qualify mechanics only; no original 13B/H100 result
is implied. CPU is default. CUDA requires separately scheduled authorization.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import traceback

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ARCHITECTURES = ("gpt2", "llama", "opt")
SEEDS = (7, 19)
CUT_COUNTS = (1, 2, 3)
INPUT_IDS = [1, 4, 9, 2, 8, 3, 10]
DONOR_IDS = [1, 4, 9, 2, 8, 3, 11]


def block_and_tail_modules(model):
    kind = model.config.model_type
    if kind == "gpt2":
        blocks = model.transformer.h
        tail = [("final_norm", model.transformer.ln_f)]
    elif kind == "llama":
        blocks = model.model.layers
        tail = [("final_norm", model.model.norm)]
    elif kind == "opt":
        decoder = model.model.decoder
        blocks = decoder.layers
        tail = []
        if decoder.final_layer_norm is not None:
            tail.append(("final_norm", decoder.final_layer_norm))
        if decoder.project_out is not None:
            tail.append(("project_out", decoder.project_out))
    else:
        raise ValueError("unsupported fixture")
    return [(f"block:{i}", block) for i, block in enumerate(blocks)] + tail + [("lm_head", model.lm_head)]


def observe(model, fn):
    visits = []
    with ExitStack() as hooks:
        for name, module in block_and_tail_modules(model):
            handle = module.register_forward_pre_hook(lambda _m, _a, n=name: visits.append(n))
            hooks.callback(handle.remove)
        output = fn()
    return output, visits


def acquire_case(model, seed, cut_count):
    import torch
    from OSDI_Evaluation.resubmission_continuation.baseline import RetainedWorker
    from OSDI_Evaluation.resubmission_continuation.reference import full_reference
    from djinn.server.continuation_contract import SCHEMA
    from djinn.server.continuation_executor import ContinuationExecutor
    from djinn.server.persistent_state_store import PersistentStateStore

    kind = model.config.model_type
    device = next(model.parameters()).device
    cut = cut_count - 1
    if type(cut_count) is not int or cut_count not in CUT_COUNTS:
        raise ValueError("explicit fixture cut count required")
    ids = torch.tensor([INPUT_IDS], dtype=torch.long, device=device)
    donor_ids = torch.tensor([DONOR_IDS], dtype=torch.long, device=device)
    extra = {"attention_mask": torch.ones_like(ids)}
    if kind != "opt":
        extra["position_ids"] = torch.arange(len(INPUT_IDS), device=device).unsqueeze(0) + 3
    inputs = {"input_ids": ids, **extra}
    fingerprint = f"random-fixture:{kind}:{seed}"
    store = PersistentStateStore(device=device, host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    baseline = RetainedWorker(model, fingerprint)
    row = {
        "case_id": f"{kind}:{seed}:{cut_count}", "architecture": kind,
        "seed": seed, "cut_count": cut_count, "cut_zero_based": cut,
        "layer_count": 3, "input_ids": INPUT_IDS, "donor_ids": DONOR_IDS,
        "model_config": model.config.to_dict(), "visits": {},
        "expected_output_shape": [1, len(INPUT_IDS), 128],
        "endpoint": "complete_model_logits", "transport": "in_process_component",
    }
    payload = {}

    def call(values=None, **request):
        return executor.execute(model, values or {}, owner="A", fingerprint=fingerprint,
                                request={"schema": SCHEMA, **request})

    def save(name, fn, extract=lambda x: x):
        output, row["visits"][name] = observe(model, fn)
        payload[name] = extract(output).detach().to("cpu", copy=True)
        return output

    try:
        with torch.no_grad():
            save("native", lambda: full_reference(model, ids, cut, inputs=extra), lambda z: z[0])
            save("native_repeat", lambda: full_reference(model, ids, cut, inputs=extra), lambda z: z[0])
            _, donor_hidden = full_reference(model, donor_ids, cut, inputs=extra)
            donor = donor_hidden[:, -1:, :].detach().clone()
            del donor_hidden
            save("native_patch", lambda: full_reference(model, ids, cut, donor=donor,
                 update="donor_all_channels", inputs=extra), lambda z: z[0])
            _, recipient = save("capture", lambda: call(inputs, op="capture", cut=cut, role="recipient"),
                                lambda z: z[0]["logits"])
            _, donor_meta = call({"input_ids": donor_ids, **extra}, op="capture", cut=cut, role="donor")
            _, retained_handle = save("retained_capture", lambda: baseline.capture("A", ids, cut, **extra), lambda z: z[0])
            row["park_result"] = store.park_session("A")
            baseline.park("A", retained_handle)
            for name, update in (("identity", "identity"), ("patch", "donor_all_channels")):
                _, meta = save("resume_" + name, lambda update=update: call(op="resume", handle=recipient["handle"],
                    update=update, **({"donor": donor_meta["handle"]} if update != "identity" else {})),
                    lambda z: z[0]["logits"])
                row["region_" + name] = meta["execution_region"]
                save("retained_" + name, lambda update=update: baseline.resume("A", retained_handle,
                     update=update, **({"donor": donor} if update != "identity" else {})))
            # A second identity request must recover the immutable original,
            # even after the intervention consumed a working copy.
            save("resume_identity_after_patch", lambda: call(op="resume", handle=recipient["handle"], update="identity"),
                 lambda z: z[0]["logits"])
    finally:
        executor.release_session_metadata("A")
        store.release_session("A")
        baseline.close("A")
        row["cleanup"] = {"store_entries": len(store._entries), "records": len(executor._records),
                          "baseline_states": len(baseline.states)}
    return row, payload


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--scheduled-gpu-qualification", action="store_true")
    args = ap.parse_args()
    if args.device == "cuda" and not args.scheduled_gpu_qualification:
        ap.error("CUDA requires a main-scheduled idle GPU; this flag is not a reservation")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    import transformers
    from OSDI_Evaluation.resubmission_continuation.evidence import snapshot, seal, write_json, verify
    from OSDI_Evaluation.resubmission_continuation.fixtures import tiny_model
    from endpoint_reduce import reduce_report
    if transformers.__version__ != "4.44.2":
        raise RuntimeError("the production named adapter is pinned to transformers 4.44.2")
    torch.set_num_threads(1)
    extras = list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
    for name in ARCHITECTURES:
        module = __import__(f"transformers.models.{name}.modeling_{name}", fromlist=["_"])
        extras.append(Path(inspect.getfile(module)))
    out = snapshot(args.out, extras)
    report = {"schema": "original-whitebox-endpoint/1", "completed": False,
        "performance_comparison": False, "original_checkpoint_qualified": False,
        "public_path_qualified": False, "physical_reclamation_qualified": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "device": args.device,
                        "dtype": "float32"},
        "expected_cases": [f"{a}:{s}:{c}" for a in ARCHITECTURES for s in SEEDS for c in CUT_COUNTS], "rows": []}
    try:
        for architecture in ARCHITECTURES:
            for seed in SEEDS:
                model = tiny_model(architecture, seed).to(args.device)
                for cut_count in CUT_COUNTS:
                    row, payload = acquire_case(model, seed, cut_count)
                    row["tensor_file"] = f"{architecture}-{seed}-{cut_count}.pt"
                    torch.save(payload, out / row["tensor_file"])
                    report["rows"].append(row)
                del model
        report["completed"] = True
    except BaseException as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
    finally:
        report["environment"]["cuda_initialized"] = torch.cuda.is_initialized()
        write_json(out / "report.json", report)
        reduction = reduce_report(report, lambda row: torch.load(out / row["tensor_file"], weights_only=True, map_location="cpu"))
        write_json(out / "reduction.json", reduction)
        seal(out)
        verify(out)
    print(json.dumps({"qualified": reduction["qualified"], "cases": len(report["rows"]),
                      "scope": "component_correctness_only", "out": str(out)}))
    return 0 if reduction["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
