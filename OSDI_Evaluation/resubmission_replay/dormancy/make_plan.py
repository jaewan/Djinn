"""Derive a pilot plan from a fixture, so the two cannot drift apart.

The plans were hand-written, which is how base_ids and the fixture's tokenizer
come apart: the ids are only meaningful for the tokenizer that produced them,
and nothing in a hand-edited plan notices when the model changes underneath
them. A plan built here carries the fixture's own ids, its model, its revision
and its digest, and refuses to emit anything if they disagree.

  python -m ...dormancy.make_plan <fixture.json> <out.json> --profile smoke|pilot
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
DJINN_PY = "/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python"
VLLM_PY = "/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-r7-incumbent-complete-py311/bin/python"

PROFILES = {
    # A single short session: does the machinery run end to end at all.
    "smoke": dict(workload=dict(sessions=1, turns=2, think_seconds=5.0,
                                generated_tokens=8, dtype="float16"),
                  budget=dict(max_cells=4, max_sessions=4, max_wall_seconds=1800)),
    # The real operating point: a think time long enough that a dormant session
    # is genuinely dormant rather than briefly paused.
    "pilot": dict(workload=dict(sessions=1, turns=3, think_seconds=60.0,
                                generated_tokens=32, dtype="float16"),
                  budget=dict(max_cells=10, max_sessions=96, max_wall_seconds=14400)),
}


def build(fixture_path: Path, profile: str) -> dict:
    fixture = json.loads(fixture_path.read_text())
    if fixture.get("schema") != "dormancy-fixture/1":
        raise SystemExit(f"{fixture_path} is not a dormancy fixture")
    ids = fixture["prompt_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if digest != fixture["ids_sha256"]:
        raise SystemExit(
            f"{fixture_path} ids do not match its own digest; the fixture was "
            f"edited after it was built and nothing downstream would notice")

    spec = PROFILES[profile]
    workload = dict(spec["workload"], prompt_tokens=fixture["prompt_tokens"],
                    suffix_tokens=fixture["suffix_tokens"],
                    model=fixture["model"], revision=fixture["revision"])
    return {
        "repo": str(REPO),
        "base_ids": ids,
        "fixture": {
            "source": f"plans/{fixture_path.name}",
            "model": fixture["model"],
            "revision": fixture["revision"],
            "ids_sha256": fixture["ids_sha256"],
            "note": "Llama-3-8B: 8 GQA KV heads, 8192 context, no sliding window "
                    "-- 1.00 GiB of KV per full-length session, so vLLM's eviction "
                    "knee sits near 24-29 sessions. Chosen because Djinn's KV "
                    "continuation adapter accepts only LlamaForCausalLM, "
                    "GPT2LMHeadModel and OPTForCausalLM; Mistral is refused, and a "
                    "refused model resumes onto nothing, so state survival would "
                    "be unmeasurable no matter how the run looked.",
        },
        "workload": workload,
        "budget": dict(spec["budget"]),
        "arms": [
            {"arm": "djinn_declared", "python": DJINN_PY},
            {"arm": "vllm_apc", "python": VLLM_PY, "gpu_memory_utilization": 0.9},
        ],
    }


def main(argv):
    if len(argv) != 4 or argv[3] not in PROFILES:
        print(__doc__)
        return 2
    plan = build(Path(argv[1]).resolve(), argv[3])
    Path(argv[2]).resolve().write_text(json.dumps(plan, indent=2))
    print(json.dumps({k: (f"<{len(v)} ids>" if k == "base_ids" else v)
                      for k, v in plan.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
