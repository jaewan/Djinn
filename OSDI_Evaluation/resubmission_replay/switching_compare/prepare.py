"""Freeze one R9-AB specification and independently check cached geometry on CPU."""
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, write_json
from OSDI_Evaluation.resubmission_replay.switching_compare import contract
from OSDI_Evaluation.resubmission_replay.switching_policy import policy


def prepare(out, cache):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("preparation requires CUDA_VISIBLE_DEVICES='' before Python starts")
    import torch
    import transformers
    torch.set_num_threads(1)
    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation must not see or initialize CUDA")
    if torch.__version__ != "2.8.0+cu128" or transformers.__version__ != "4.44.2":
        raise RuntimeError("qualification uses the pinned torch/transformers environment")
    selected = contract.protocol()
    config_paths = [cache / ("models--" + m["model_id"].replace("/", "--")) /
                    "snapshots" / m["revision"] / "config.json" for m in selected["models"].values()]
    sources = [Path(__file__), Path(contract.__file__), Path(policy.__file__),
               Path(transformers.__file__).parent / "models/gpt2/modeling_gpt2.py",
               Path(transformers.__file__).parent / "generation/utils.py", *config_paths]
    snapshot(out, extra=sources)
    write_json(out / "protocol.json", selected)
    qualified = False
    try:
        geometry = {}
        for (key, identity), config_path in zip(selected["models"].items(), config_paths):
            config = json.loads(config_path.read_text())
            if any(config.get(field) != expected for field, expected in {
                "model_type": "gpt2", "n_layer": identity["n_layer"], "n_embd": identity["n_embd"],
                "n_positions": 1024, "vocab_size": 50257}.items()):
                raise ValueError("cached checkpoint geometry differs: " + key)
            with torch.device("meta"):
                model = transformers.GPT2LMHeadModel(transformers.GPT2Config.from_dict(config)).half()
            params = dict(model.named_parameters(remove_duplicate=False))
            buffers = dict(model.named_buffers(remove_duplicate=False))
            ring_bytes = sum(((value.numel() * value.element_size() + 15) // 16) * 16
                             for value in model.state_dict().values())
            weight_bytes = sum(value.numel() * value.element_size() for value in model.parameters())
            aux_bytes = sum(value.numel() * value.element_size() for value in buffers.values())
            if (set(params) != contract.expected_parameter_names(key)
                    or set(buffers) != set(contract.expected_buffer_inventory(key))
                    or (ring_bytes, weight_bytes, aux_bytes) != tuple(identity[field] for field in
                         ("expected_ring_bytes", "expected_weight_bytes", "expected_aux_bytes"))):
                raise ValueError("independent meta inventory disagrees with contract: " + key)
            weights = sorted(config_path.parent.glob("*.safetensors"))
            if not weights or any(not value.is_file() for value in weights):
                raise ValueError("cached safetensors must be materialized: " + key)
            geometry[key] = {"identity": identity, "config_sha256": digest(config_path),
                "ring_bytes": ring_bytes, "unique_weight_bytes": weight_bytes, "aux_bytes": aux_bytes,
                "parameter_names": sorted(params), "buffer_names": sorted(buffers),
                "weight_blobs": [{"path": str(path), "resolved": str(path.resolve()),
                    "bytes": path.stat().st_size, "sha256": digest(path)} for path in weights]}
            del model, params, buffers
        write_json(out / "checkpoint_geometry.json", geometry)
        plans = {}
        for arm, placement in (("djinn", "contiguous"), ("baseline", "packed")):
            sizes = contract.footprints(arm)
            rows = policy.plan_lru(selected["trace"], sizes, selected["gpu_weight_budget_bytes"], placement)
            plans[arm] = {"rows": rows, "summary": policy.audit_lru_history(selected["trace"], sizes,
                         selected["gpu_weight_budget_bytes"], rows, placement),
                         "basis": "prospective geometry/policy, not an observed GPU or performance result"}
        write_json(out / "policy_expectations.json", plans)
        qualified = not torch.cuda.is_initialized()
        write_json(out / "summary.json", {"schema": "r9ab-scope/1", "qualified": qualified,
            "cuda_initialized": torch.cuda.is_initialized(), "gpu_model_qualification": False,
            "python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
            "checkpoint_weights_copied": False, "checkpoint_weight_hashes_verified": True,
            "note": "Scope source snapshot is not the later executed-arm build freeze."})
    except BaseException as exc:
        import traceback
        write_json(out / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        seal(out)
    return 0 if qualified else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, default=Path("/home/anna_yoon/.cache/huggingface/hub"))
    args = parser.parse_args()
    raise SystemExit(prepare(args.out, args.hf_cache))
