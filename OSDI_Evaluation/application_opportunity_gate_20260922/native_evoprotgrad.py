"""Bounded upstream EvoProtGrad state/flow screen; never initializes CUDA."""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch
import transformers


def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def storage_key(t):
    s = t.untyped_storage()
    return (str(t.device), s._cdata)


def census(root, model=None):
    """Walk owned application attributes and saved autograd tensors, alias-aware."""
    model_storages = {} if model is None else {
        storage_key(t): t.untyped_storage().nbytes()
        for t in list(model.parameters()) + list(model.buffers())
    }
    seen = {}  # Keep wrappers alive so Python cannot recycle their ids during walk.
    explicit, saved = {}, {}
    unavailable = []
    nodes = 0

    def tensor(t, path, in_graph):
        key = storage_key(t)
        target = saved if in_graph else explicit
        target.setdefault(key, {"bytes": t.untyped_storage().nbytes(),
                                "path": path, "shape": list(t.shape),
                                "dtype": str(t.dtype), "device": str(t.device)})
        if t.grad_fn is not None:
            graph(t.grad_fn, path + ".grad_fn")

    def graph(fn, path):
        nonlocal nodes
        if id(fn) in seen:
            return
        seen[id(fn)] = fn
        nodes += 1
        for name in dir(fn):
            if name.startswith("_saved_"):
                try:
                    walk(getattr(fn, name), path + "." + name, True)
                except RuntimeError as exc:
                    unavailable.append({"path": path + "." + name,
                                        "reason": str(exc).splitlines()[0]})
        for i, (nxt, _) in enumerate(fn.next_functions):
            if nxt is not None:
                graph(nxt, path + ".next" + str(i))

    def walk(obj, path, in_graph=False):
        if id(obj) in seen:
            return
        seen[id(obj)] = obj
        if isinstance(obj, torch.Tensor):
            tensor(obj, path, in_graph)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, path + "." + str(k), in_graph)
        elif isinstance(obj, (tuple, list)):
            for i, v in enumerate(obj):
                walk(v, path + "." + str(i), in_graph)
        elif isinstance(obj, torch.nn.Module) or type(obj).__module__.startswith("evo_prot_grad"):
            walk(vars(obj), path, in_graph)

    walk(root, "root")
    private = {k: v for k, v in {**saved, **explicit}.items() if k not in model_storages}
    hidden = {k: v for k, v in saved.items() if k not in explicit and k not in model_storages}
    return {"model_parameter_and_buffer_unique_bytes": sum(model_storages.values()),
            "private_reachable_unique_bytes": sum(v["bytes"] for v in private.values()),
            "private_explicit_unique_bytes": sum(v["bytes"] for k, v in explicit.items() if k not in model_storages),
            "private_graph_only_unique_bytes": sum(v["bytes"] for v in hidden.values()),
            "private_unique_storages": len(private), "autograd_nodes": nodes,
            "unavailable_saved_fields": unavailable,
            "private_storage_inventory": list(private.values())}


def validate_census():
    x = torch.arange(4096, dtype=torch.float32, requires_grad=True)
    y = (x * x).sum()
    before = census(y)
    after = census(y.detach())
    assert before["private_reachable_unique_bytes"] == x.untyped_storage().nbytes() + 4
    assert after["private_reachable_unique_bytes"] == 4
    return {"before": before, "after": after}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    source = a.assets / "source/EvoProtGrad"
    sys.path.insert(0, str(source.resolve()))
    import evo_prot_grad
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    command = {"argv": sys.argv, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "python": sys.version, "platform": platform.platform(),
               "torch": torch.__version__, "transformers": transformers.__version__,
               "numpy": np.__version__, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
               "affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads()}
    (a.out / "COMMAND.json").write_text(json.dumps(command, indent=2) + "\n")
    results = {"status": "RUNNING", "census_control": validate_census(), "arms": {}}
    try:
        for arm in ("native", "detach_wildtype_constants"):
            begin = time.monotonic()
            model = transformers.EsmForMaskedLM.from_pretrained(a.assets / "model", local_files_only=True)
            tokenizer = transformers.AutoTokenizer.from_pretrained(a.assets / "model", local_files_only=True)
            expert = evo_prot_grad.get_expert("esm", scoring_strategy="pseudolikelihood_ratio",
                                             model=model, tokenizer=tokenizer, device="cpu")
            initial_model = {n: digest(t) for n, t in model.state_dict().items()}
            search = evo_prot_grad.DirectedEvolution(
                experts=[expert], parallel_chains=1, n_steps=20, max_mutations=10,
                output="best", wt_fasta=str(source / "test/gfp.fasta"), random_seed=17)
            if arm == "detach_wildtype_constants":
                expert._wt_oh = expert._wt_oh.detach()
                expert.variant_scoring.wt_score_cache = expert.variant_scoring.wt_score_cache.detach()
                gc.collect()
            entry = {"initialized": census(search, model), "setup_ms": (time.monotonic() - begin) * 1000,
                     "events": [], "gradients": []}
            original_product = search._product_of_experts
            original_gradient = search._compute_gradients
            run_begin = time.monotonic()

            def product(this, inputs):
                t0 = time.monotonic()
                result = original_product(inputs)
                entry["events"].append({"kind": "score", "start_ms": (t0-run_begin)*1000,
                                        "end_ms": (time.monotonic()-run_begin)*1000,
                                        "sequences": list(inputs)})
                return result

            def gradients(this, ohs, score):
                t0 = time.monotonic()
                result = original_gradient(ohs, score)
                entry["events"].append({"kind": "gradient", "start_ms": (t0-run_begin)*1000,
                                        "end_ms": (time.monotonic()-run_begin)*1000,
                                        "shape": list(result.shape)})
                entry["gradients"].append(digest(result))
                return result

            search._product_of_experts = types.MethodType(product, search)
            search._compute_gradients = types.MethodType(gradients, search)
            variants, scores = search()
            entry["instrumented_run_ms"] = (time.monotonic() - run_begin) * 1000
            # Remove observer closures before the application-root census.
            del search._product_of_experts, search._compute_gradients
            gc.collect()
            entry["returned"] = census(search, model)
            entry["variants"] = variants
            entry["scores"] = scores.tolist()
            histories = torch.stack(search.chains_oh_history)
            score_history = torch.stack(search.PoE_history)
            entry["history_digest"] = digest(histories)
            entry["score_history_digest"] = digest(score_history)
            entry["history_payload_bytes"] = histories.numel() * histories.element_size() + score_history.numel() * score_history.element_size()
            entry["sequence_length"] = search.chains_oh.shape[-2]
            entry["model_unchanged"] = initial_model == {n: digest(t) for n, t in model.state_dict().items()}
            entry["steps"] = len(search.PoE_history)
            assert entry["model_unchanged"] and entry["steps"] == 20
            assert len(entry["gradients"]) == 40
            assert np.isfinite(scores).all()
            np.savez(a.out / (arm + ".npz"), chains=histories.numpy(), scores=score_history.numpy(),
                     returned_scores=scores, returned_variants=np.array(variants))
            results["arms"][arm] = entry
            (a.out / (arm + ".json")).write_text(json.dumps(entry, indent=2) + "\n")
            print(arm, entry["initialized"]["private_reachable_unique_bytes"],
                  entry["returned"]["private_reachable_unique_bytes"], flush=True)
            del search, expert, model, tokenizer, original_product, original_gradient
            gc.collect()
        native, detached = results["arms"].values()
        checks = {key: native[key] == detached[key] for key in
                  ("variants", "scores", "history_digest", "score_history_digest", "gradients")}
        results["exact_checks"] = checks
        assert all(checks.values()), checks
        assert detached["initialized"]["private_graph_only_unique_bytes"] == 0
        results["status"] = "PASS_NATIVE_STATE_AND_FLOW_SCREEN"
    except BaseException as exc:
        results["status"] = "FAIL"
        results["error"] = repr(exc)
        raise
    finally:
        (a.out / "RESULT.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
