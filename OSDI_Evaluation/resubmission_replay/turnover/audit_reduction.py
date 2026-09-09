"""Correct the reducer on one immutable saved capture; never reacquire GPU data.

The old reduction is reproduced from its captured source, then retained beside
the stronger reduction and saved-artifact mutations in a NEW sealed directory.
Independent expected model inventories come from pinned configs + ordinary HF
meta-device construction; no model weights, Djinn execution, or GPU are used.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import types

# Frozen artifacts are never import-cache destinations, even without CLI -B.
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import contract
import public
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json


def load_captured_reducer(path):
    """Evaluate preserved source without an import loader or .pyc side effect."""
    module = types.ModuleType("r9aa_original_captured_reducer")
    module.__file__ = str(path)
    exec(compile(Path(path).read_bytes(), str(path), "exec"), module.__dict__)
    return module


def independent_inventory(cache):
    import torch
    import transformers
    if transformers.__version__ != "4.44.2":
        raise RuntimeError("bounded inventory requires the pinned transformers 4.44.2")
    source = Path(transformers.__file__).parent / "models/gpt2/modeling_gpt2.py"
    rows, sources = {}, [source]
    for key, identity in contract.MODELS.items():
        path = cache / ("models--" + identity["name"].replace("/", "--")) / "snapshots" / identity["revision"] / "config.json"
        config = json.loads(path.read_text())
        if config["model_type"] != "gpt2" or config["n_layer"] != contract.LAYER_COUNTS[identity["name"]] or config["n_positions"] != 1024:
            raise ValueError("pinned model geometry differs from the bounded inventory")
        with torch.device("meta"):
            model = transformers.GPT2LMHeadModel(transformers.GPT2Config.from_dict(config)).half()
        parameters = [name for name, _ in model.named_parameters(remove_duplicate=False)]
        modules = dict(model.named_modules())
        buffers = {}
        for name, value in model.named_buffers(remove_duplicate=False):
            parent, _, leaf = name.rpartition(".")
            persistent = leaf not in modules[parent]._non_persistent_buffers_set
            buffers[name] = {"name": name, "shape": list(value.shape), "dtype": str(value.dtype),
                "bytes": value.numel() * value.element_size(), "persistent": persistent,
                "classification": "persistent_state_dict" if persistent else "auxiliary_nonpersistent"}
        expected = contract.expected_buffer_inventory(identity["name"])
        qualified = (set(parameters) == contract.expected_parameter_names(identity["name"])
                     and len(parameters) == len(set(parameters)) and buffers == expected)
        rows[key] = {"identity": identity, "config": str(path), "config_sha256": digest(path),
            "n_layer": config["n_layer"], "n_positions": config["n_positions"],
            "buffer_inventory": buffers, "parameter_names": parameters, "qualified": qualified}
        sources.append(path)
        del model
    result = {"schema": "r9aa-independent-inventory/1", "transformers": transformers.__version__,
        "source": str(source), "source_sha256": digest(source), "models": rows,
        "qualified": all(row["qualified"] for row in rows.values()),
        "construction_device": "meta", "model_weights_loaded": False, "cuda_initialized": torch.cuda.is_initialized()}
    return result, sources


def run(capture, out, cache):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("audit must run with CUDA_VISIBLE_DEVICES='' before Python starts")
    import torch
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 0 or torch.cuda.is_initialized():
        raise RuntimeError("CPU-only audit must not see or initialize CUDA")
    capture, out = capture.resolve(), out.resolve()
    if out.is_relative_to(capture):
        raise ValueError("corrected audit must not write inside the original capture")
    verify(capture)
    original_manifest_hash = digest(capture / "manifest.json")
    inventory, independent_sources = independent_inventory(cache)
    snapshot(out, extra=list(HERE.glob("*.py")) + list(HERE.glob("*.md")) + independent_sources)
    write_json(out / "independent_inventory.json", inventory)
    code = 2
    try:
        original_reducer = capture / "executed_source/OSDI_Evaluation/resubmission_replay/turnover/contract.py"
        old = load_captured_reducer(original_reducer)
        report = json.loads((capture / "result.json").read_text())
        trace = json.loads((capture / "worker_trace.json").read_text())
        report.update(copies=trace["copies"], d2h_copies=trace["d2h_copies"],
                      source_unchanged=public.source_boundary_valid(capture))
        native = json.loads((capture / "native.json").read_text())
        frozen = json.loads((capture / "protocol.json").read_text())
        tensor_cache = {}
        def load(name):
            path = (capture / name).resolve()
            if not path.is_relative_to(capture):
                raise ValueError("tensor path escapes source capture")
            if name not in tensor_cache:
                tensor_cache[name] = torch.load(path, map_location="cpu", weights_only=True)
            return tensor_cache[name]
        old_result = old.reduce_capture(report, native, frozen, load)
        new_result = contract.reduce_capture(report, native, frozen, load)
        saved_old = json.loads((capture / "reduction.json").read_text())
        write_json(out / "reduction_original_reproduced.json", old_result)
        write_json(out / "reduction_corrected.json", new_result)
        fp_a, fp_b = [report["executions"][i]["fingerprint"] for i in (0, 1)]
        def clear_all_buffers(value):
            if isinstance(value, dict):
                for key, member in value.items():
                    if key == "buffers" and isinstance(member, list):
                        member.clear()
                    else:
                        clear_all_buffers(member)
            elif isinstance(value, list):
                for member in value:
                    clear_all_buffers(member)
        mutations = {
            "delete_A2_buffers": lambda r: r["executions"][2]["after"]["models"][fp_a].__setitem__("buffers", []),
            "delete_all_buffer_inventories": clear_all_buffers,
            "duplicate_A2_buffer_preserving_count": lambda r: r["executions"][2]["after"]["models"][fp_a]["buffers"].__setitem__(
                -1, copy.deepcopy(r["executions"][2]["after"]["models"][fp_a]["buffers"][0])),
            "final_B_parameter_still_cuda": lambda r: r["final"]["models"][fp_b]["parameters"][0].__setitem__("device", "cuda:0"),
            "final_B_buffer_still_cuda": lambda r: r["final"]["models"][fp_b]["buffers"][0].__setitem__("device", "cuda:0"),
            "truncate_final_B_parameter_inventory": lambda r: r["final"]["models"][fp_b]["parameters"].pop(),
            "stale_close_error": lambda r: r["controls"]["stale_model"]["close"].__setitem__("status", "error"),
            "decoded_wire_success_normalized_error": lambda r: r["controls"]["stale_model"]["decoded_wire_response"].__setitem__("status", "success"),
            "decoded_wire_wrong_code": lambda r: r["controls"]["stale_model"]["decoded_wire_response"]["metrics"].__setitem__("error_code", "UNRELATED"),
            "decoded_wire_unexpected_result": lambda r: r["controls"]["stale_model"]["decoded_wire_response"].__setitem__("result", "unexpected.pt"),
        }
        mutation_rows = []
        for name, mutate in mutations.items():
            mutant = copy.deepcopy(report)
            mutate(mutant)
            before = old.reduce_capture(mutant, native, frozen, load)
            after = contract.reduce_capture(mutant, native, frozen, load)
            mutation_rows.append({"name": name, "old_qualified": before["qualified"], "corrected_qualified": after["qualified"],
                "corrected_failed_obligations": [k for k, passed in after["checks"].items() if not passed]})
        write_json(out / "mutation_results.json", mutation_rows)
        verify(capture)
        unchanged = digest(capture / "manifest.json") == original_manifest_hash
        qualified = (inventory["qualified"] and old_result == saved_old and new_result["qualified"] and unchanged
                     and all(r["old_qualified"] and not r["corrected_qualified"] for r in mutation_rows)
                     and not torch.cuda.is_initialized())
        result = {"schema": "r9aa-corrected-reduction-audit/1", "qualified": qualified,
            "source_capture": str(capture), "source_manifest_sha256": original_manifest_hash,
            "original_reducer_sha256": digest(original_reducer), "corrected_reducer_sha256": digest(HERE / "contract.py"),
            "original_reproduced_exactly": old_result == saved_old, "original_capture_unchanged": unchanged,
            "old_pass_count": old_result["pass_count"], "corrected_pass_count": new_result["pass_count"],
            "mutations": len(mutation_rows), "all_corrected_mutations_fail": all(not r["corrected_qualified"] for r in mutation_rows),
            "gpu_rerun": False, "tolerance_changed": False, "cuda_initialized": torch.cuda.is_initialized()}
        write_json(out / "audit.json", result)
        print(json.dumps(result), flush=True)
        code = 0 if qualified else 2
    except BaseException as exc:
        import traceback
        write_json(out / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        seal(out)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, default=Path(os.environ.get("HF_HUB_CACHE", "/home/anna_yoon/.cache/huggingface/hub")))
    args = parser.parse_args()
    return run(args.capture, args.out, args.hf_cache)


if __name__ == "__main__":
    raise SystemExit(main())
