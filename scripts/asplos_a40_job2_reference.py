"""Resident A40 reference signatures for the prospective Job 2 seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--turns", type=int, required=True)
    parser.add_argument("--tool-tokens", type=int, required=True)
    parser.add_argument("--reason-tokens", type=int, required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    report = (
        Path(args.report)
        if args.report
        else Path(os.environ["DJINN_RECORDED_ARTIFACT_DIR"]) / "reference"
    )
    report.mkdir(parents=True, exist_ok=False)
    seeds = [int(value) for value in args.seeds.split(",")]

    expected_json = os.environ.get("DJINN_EXPECTED_MODEL_MANIFEST_JSON")
    if not expected_json:
        raise SystemExit("reference generation requires a recorded model manifest")
    from asplos_experiment import huggingface_snapshot_facts

    expected_model = json.loads(expected_json)
    observed_model = huggingface_snapshot_facts(args.model_id, args.model_revision)
    for field in ("model_id", "revision", "files"):
        if observed_model.get(field) != expected_model.get(field):
            raise SystemExit(f"model snapshot provenance mismatch: {field}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("Job 2 resident reference requires the A40")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).eval().to("cuda:0")

    def signature(output):
        logits = output.logits[0, -1].float().contiguous().cpu()
        result = {
            "shape": list(logits.shape),
            "sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
            "top5": logits.topk(5).indices.tolist(),
        }
        del logits
        return result

    signatures = {}
    baseline_allocated_bytes = int(torch.cuda.memory_allocated(0))
    torch.cuda.reset_peak_memory_stats(0)
    with torch.no_grad():
        for seed in seeds:
            base_token = 100 + (seed % 4096)
            input_ids = torch.tensor(
                [[(base_token + index) % 20000 + 1 for index in range(args.prompt_tokens)]],
                dtype=torch.long,
                device="cuda:0",
            )
            output = model(input_ids=input_ids, use_cache=True)
            seed_signatures = {"prefill": signature(output)}
            past = output.past_key_values
            step = 0
            for turn in range(args.turns):
                tool_ids = torch.tensor(
                    [[(base_token + index) % 20000 + 1
                      for index in range(args.tool_tokens)]],
                    dtype=torch.long,
                    device="cuda:0",
                )
                output = model(
                    input_ids=tool_ids,
                    past_key_values=past,
                    use_cache=True,
                )
                seed_signatures[f"turn{turn}_tool"] = signature(output)
                past = output.past_key_values
                for decode_index in range(args.reason_tokens):
                    step += 1
                    decode_ids = torch.tensor(
                        [[(base_token + step) % 20000 + 1]],
                        dtype=torch.long,
                        device="cuda:0",
                    )
                    output = model(
                        input_ids=decode_ids,
                        past_key_values=past,
                        use_cache=True,
                    )
                    seed_signatures[
                        f"turn{turn}_decode{decode_index}"
                    ] = signature(output)
                    past = output.past_key_values
            final_ids = torch.tensor(
                [[(base_token + step + 1) % 20000 + 1]],
                dtype=torch.long,
                device="cuda:0",
            )
            output = model(
                input_ids=final_ids,
                past_key_values=past,
                use_cache=True,
            )
            seed_signatures["finalize"] = signature(output)
            signatures[str(seed)] = seed_signatures
            del output, past, input_ids, final_ids

    free_bytes, visible_total_bytes = torch.cuda.mem_get_info(0)
    gpu_uuid_result = subprocess.run(
        [
            "nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader",
            "--id=0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = {
        "schema": "djinn.asplos.a40-job2-reference/v1",
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "prompt_tokens": args.prompt_tokens,
        "turns": args.turns,
        "tool_tokens": args.tool_tokens,
        "reason_tokens": args.reason_tokens,
        "reference_dtype": "torch.float16",
        "device_name": torch.cuda.get_device_name(0),
        "gpu_uuid": gpu_uuid_result.stdout.strip(),
        "visible_total_memory_bytes": int(visible_total_bytes),
        "free_bytes_after_references": int(free_bytes),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "baseline_allocated_bytes": baseline_allocated_bytes,
        "workspace_peak_bytes": max(
            0,
            int(torch.cuda.max_memory_allocated(0)) - baseline_allocated_bytes,
        ),
        "signatures": signatures,
    }
    (report / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
