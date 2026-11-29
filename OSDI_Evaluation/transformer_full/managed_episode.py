"""One complete client-directed head-intervention episode through Djinn."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

from .acquire import MAX_BYTES, SNAPSHOT, digest, write_json
from .workflow import (
    LAYERS, HEADS, capture_donors, composite_masks, exploration_digest,
    exploration_mask_batches, ordinary_scores, patched_forward, select_top_three,
)


PROTOCOL = Path(__file__).resolve().parents[1] / "resubmission_continuation" / "head_patching_protocol.json"
REFERENCE = PROTOCOL.parent


def load_case(torch, transformers):
    sys.path.insert(0, str(REFERENCE))
    from head_patching_screen import cases

    protocol = json.loads(PROTOCOL.read_text())
    tokenizer = transformers.AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    case = cases(protocol, tokenizer)[0]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        SNAPSHOT, local_files_only=True, torch_dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    clean = torch.tensor([case["clean_ids"]], dtype=torch.int64)
    corrupt = torch.tensor([case["corrupt_ids"]], dtype=torch.int64)
    answers = torch.tensor(case["answer_ids"], dtype=torch.int64)
    return model, case, clean, corrupt, answers


def native(output):
    import torch
    import transformers
    sys.path.insert(0, str(REFERENCE))
    from head_patching_screen import native_capture, native_patch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, case, clean, corrupt, answers = load_case(torch, transformers)
    model = model.to("cuda:0")
    answer_indices = answers.clone()
    clean, corrupt = clean.cuda(), corrupt.cuda()
    started = time.perf_counter_ns()
    _clean_logits, donors = native_capture(model, clean)
    original, _ = native_capture(model, corrupt)
    baseline = original[0, -1, answer_indices]
    candidates = [(layer, head) for layer in range(LAYERS) for head in range(HEADS)]
    rows = []
    for layer in range(LAYERS):
        patches = [[(layer, head)] for head in range(HEADS)]
        values = []
        for patch in patches:
            values.append(native_patch(model, corrupt, donors, patch)[0, -1, answer_indices])
        rows.extend(torch.stack(values).cpu())
    selected, effects = select_top_three(baseline, rows)
    composite = native_patch(model, corrupt, donors, selected)[0, -1, :].cpu()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    torch.save({"baseline": baseline, "scores": torch.stack(rows),
                "composite": composite}, output.with_suffix(".pt"))
    write_json(output, {
        "arm": "independent_native_oracle", "case": case,
        "selection": [list(site) for site in selected], "effects": effects,
        "exploration_digest": exploration_digest(baseline, rows, candidates),
        "complete_compute_ms": elapsed_ms,
        "baseline_digest": digest(torch, baseline),
        "scores_digest": digest(torch, torch.stack(rows)),
        "composite_digest": digest(torch, composite),
    })


def client(address, reference_path, output, iterations, warmup, *,
           barrier_directory=None, participants=1, client_id="0"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import transformers
    from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

    torch.set_num_threads(1)
    model, case, clean_cpu, corrupt_cpu, answers_cpu = load_case(torch, transformers)
    state = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    state_values = tuple(state.values())
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    sequence = corrupt_cpu.shape[1]
    batch_heads = 6
    explore_ids_cpu = corrupt_cpu.expand(batch_heads, -1).clone()
    explore_masks_cpu = exploration_mask_batches(torch, sequence, batch_heads)
    candidates = [(layer, head) for layer in range(LAYERS) for head in range(HEADS)]
    opened_ns = time.perf_counter_ns()
    with RemoteTensorSession(address, timeout=600, expected_max_bytes=MAX_BYTES) as session:
        clean = session.tensor(clean_cpu)
        corrupt = session.tensor(corrupt_cpu)
        explore_ids = session.tensor(explore_ids_cpu)
        explore_masks_remote = tuple(session.tensor(value) for value in explore_masks_cpu)
        answers = session.tensor(answers_cpu)
        remote_state = tuple(session.tensor(value.detach().contiguous(), immutable=True)
                             for value in state_values)
        uploaded_ns = time.perf_counter_ns()

        donor_plan = RemoteTensorPlan.capture(
            session, lambda ids, *values: capture_donors(torch, model, ids, *values),
            clean, *remote_state,
        )
        baseline_plan = RemoteTensorPlan.capture(
            session, lambda ids, answer, *values: ordinary_scores(
                torch, model, ids, answer, *values),
            corrupt, answers, *remote_state,
        )
        donors = donor_plan.run(session, clean, *remote_state)
        baseline = baseline_plan.observe(session, corrupt, answers, *remote_state)[0]
        explored_setup_ns = time.perf_counter_ns()

        explore_plan = RemoteTensorPlan.capture(
            session,
            lambda ids, masks, answer, *values: patched_forward(
                torch, model, ids, masks, answer, values[:LAYERS], values[LAYERS:],
                selected_only=True,
            ),
            explore_ids, explore_masks_remote[0], answers, *donors, *remote_state,
        )
        # Cold-certify explicitly before using the non-replaying multi-binding
        # API. This setup invocation is reported outside steady episodes.
        certified_scores = explore_plan.observe(
            session, explore_ids, explore_masks_remote[0], answers,
            *donors, *remote_state,
        )
        if not torch.allclose(
                certified_scores, reference["scores"][:batch_heads],
                rtol=1e-4, atol=1e-5):
            raise AssertionError("certified exploration batch differs from oracle")
        captured_ns = time.perf_counter_ns()
        barrier_wait_ms = 0.0
        if barrier_directory is not None:
            barrier_directory.mkdir(parents=True, exist_ok=True)
            ready = barrier_directory / f"ready-{client_id}"
            ready.write_text(json.dumps({"pid": os.getpid(), "client_id": client_id}) + "\n")
            barrier_started = time.perf_counter_ns()
            deadline = time.monotonic() + 600
            while len(tuple(barrier_directory.glob("ready-*"))) < participants:
                if time.monotonic() >= deadline:
                    raise TimeoutError("managed episode cohort barrier")
                time.sleep(0.02)
            barrier_wait_ms = (time.perf_counter_ns() - barrier_started) / 1e6
        samples = []
        profiles = []
        composite_plan = None
        composite_masks_remote = None
        composite_plan_selection = None
        expected_selection = tuple(tuple(site) for site in json.loads(
            reference_path.with_suffix(".json").read_text())["selection"])
        for index in range(warmup + iterations):
            episode_started = time.perf_counter_ns()
            scores_started = time.perf_counter_ns()
            invocation_inputs = [
                (explore_ids, mask, answers, *donors, *remote_state)
                for mask in explore_masks_remote
            ]
            score_batches = []
            for offset in range(0, len(invocation_inputs), 8):
                score_batches.extend(explore_plan.observe_many(
                    session, invocation_inputs[offset:offset + 8]
                ))
            scores = torch.cat(score_batches, dim=0)
            scores_ns = time.perf_counter_ns()
            selection, effects = select_top_three(baseline, scores)
            decision_ns = time.perf_counter_ns()
            if selection != expected_selection:
                raise AssertionError(f"selection mismatch: {selection} != {expected_selection}")
            if composite_plan is None:
                composite_masks_remote = session.tensor(
                    composite_masks(torch, sequence, selection)
                )
                composite_plan = RemoteTensorPlan.capture(
                    session,
                    lambda ids, mask, answer, *values: patched_forward(
                        torch, model, ids, mask, answer,
                        values[:LAYERS], values[LAYERS:], selected_only=False,
                    ),
                    corrupt, composite_masks_remote, answers,
                    *donors, *remote_state,
                )
                composite_plan_selection = selection
            if selection != composite_plan_selection:
                raise AssertionError("selection changed after composite certification")
            composite = composite_plan.observe(
                session, corrupt, composite_masks_remote, answers,
                *donors, *remote_state,
            )[0]
            composite_ns = time.perf_counter_ns()
            if not torch.allclose(scores, reference["scores"], rtol=1e-4, atol=1e-5):
                raise AssertionError("managed exploration differs from oracle")
            if not torch.allclose(composite, reference["composite"], rtol=1e-4, atol=1e-5):
                raise AssertionError("managed composite differs from oracle")
            ended_ns = time.perf_counter_ns()
            row = {
                "explore_ms": (scores_ns - scores_started) / 1e6,
                "client_decision_ms": (decision_ns - scores_ns) / 1e6,
                "composite_capture_execute_ms": (composite_ns - decision_ns) / 1e6,
                "validation_release_ms": (ended_ns - composite_ns) / 1e6,
                "complete_episode_ms": (ended_ns - episode_started) / 1e6,
                "selection": [list(site) for site in selection],
            }
            if index >= warmup:
                samples.append(row["complete_episode_ms"])
                profiles.append(row)
        session.release(composite_masks_remote)
        before_close = session.stats()
    write_json(output, {
        "arm": "djinn_managed_episode", "case_id": case["id"],
        "count": len(samples), "median_ms": statistics.median(samples),
        "max_ms": max(samples), "profiles": profiles,
        "upload_ms": (uploaded_ns - opened_ns) / 1e6,
        "capture_and_cold_setup_ms": (captured_ns - uploaded_ns) / 1e6,
        "donor_and_baseline_setup_ms": (explored_setup_ns - uploaded_ns) / 1e6,
        "cuda_initialized": torch.cuda.is_initialized(),
        "client_id": client_id, "participants": participants,
        "barrier_wait_ms": barrier_wait_ms,
        "selection": [list(site) for site in expected_selection],
        "before_close": before_close,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    command = sub.add_parser("native")
    command.add_argument("--output", required=True, type=Path)
    command = sub.add_parser("client")
    command.add_argument("--address", required=True)
    command.add_argument("--reference", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--iterations", type=int, default=2)
    command.add_argument("--warmup", type=int, default=1)
    command.add_argument("--barrier-directory", type=Path)
    command.add_argument("--participants", type=int, default=1)
    command.add_argument("--client-id", default="0")
    args = parser.parse_args()
    try:
        if args.mode == "native":
            native(args.output)
        else:
            client(args.address, args.reference, args.output,
                   args.iterations, args.warmup,
                   barrier_directory=args.barrier_directory,
                   participants=args.participants, client_id=args.client_id)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
