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
# Djinn is given this much host memory (--host-swap-pool-gb). B' is given the
# SAME, because otherwise the comparison answers "does having somewhere to
# spill help", not "does decoupling a session's lifetime help".
#
# 32 GB, not 96. The arms do not allocate a declared tier the same way: Djinn's
# pool fills lazily, LMCache takes its up front. 96 GB therefore cost nothing on
# one arm and took a 125 GB shared host to 1 GB free on the other, stalling a
# CPU past the soft-lockup watchdog. 32 GB holds about 61 sessions of KV at
# 4096 tokens, which is past vLLM's measured eviction knee near N=48 -- enough
# to show the difference without taking the machine down. check_host_tier
# refuses anything this host cannot survive, for both arms.
HOST_TIER_GB = 32.0
DJINN_PY = "/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python"
VLLM_PY = "/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-r7-incumbent-complete-py311/bin/python"

PROFILES = {
    # Short prompt on purpose. Whether a session resumes onto prior state and
    # whether an 8k eager-attention prefill fits in 44 GB are different
    # questions, and answering them in one run answers neither.
    "diagnostic": dict(workload=dict(sessions=1, turns=2, think_seconds=5.0,
                                     generated_tokens=8, dtype="float16",
                                     think_jitter=0.25, session_marker_tokens=32),
                       budget=dict(max_cells=2, max_sessions=2, max_wall_seconds=1200)),
    # A single short session: does the machinery run end to end at all.
    "smoke": dict(workload=dict(sessions=1, turns=2, think_seconds=5.0,
                                generated_tokens=8, dtype="float16",
                                     think_jitter=0.25, session_marker_tokens=32),
                  budget=dict(max_cells=4, max_sessions=4, max_wall_seconds=1800)),
    # The real operating point: a think time long enough that a dormant session
    # is genuinely dormant rather than briefly paused.
    # The operating point both arms can actually reach on a 44 GiB A40.
    # Djinn's continuation adapter requires eager attention, which materialises
    # the attention matrix: ~15.7 GiB at 8k on top of a 27.8 GiB fixed
    # footprint, against a 44.45 GiB card -- measured, not predicted, when an
    # 8192-token cell died asking for exactly 16.05 GiB. At 4k the same term is
    # ~4.1 GiB and both arms run. vLLM pays 0.84 GiB either way because flash
    # attention never materialises it, which is a real asymmetry between the
    # systems and is reported rather than designed around silently.
    # The design's own words: "at T = 600 s the restore path is idle and memory
    # binds, which is where the claim lives". T=60 is the low end of the sweep,
    # where the design predicts Djinn ties or loses.
    "pilot_T600": dict(workload=dict(sessions=1, turns=3, think_seconds=600.0,
                                     generated_tokens=32, dtype="float16",
                                     think_jitter=0.25, session_marker_tokens=32),
                       budget=dict(max_cells=8, max_sessions=96,
                                   max_wall_seconds=36000)),
    "pilot_4k": dict(workload=dict(sessions=1, turns=3, think_seconds=60.0,
                                   generated_tokens=32, dtype="float16",
                                   think_jitter=0.25, session_marker_tokens=32),
                     budget=dict(max_cells=10, max_sessions=96,
                                 max_wall_seconds=14400)),
    "pilot": dict(workload=dict(sessions=1, turns=3, think_seconds=60.0,
                                generated_tokens=32, dtype="float16",
                                   think_jitter=0.25, session_marker_tokens=32),
                  budget=dict(max_cells=10, max_sessions=96, max_wall_seconds=14400)),
}


def _context_limit(model: str, revision: str):
    """The model's own context window, or None when it cannot be read."""
    try:
        import transformers
        config = transformers.AutoConfig.from_pretrained(
            model, revision=revision, local_files_only=True)
    except Exception:
        return None      # unknown, and unknown is recorded rather than assumed
    return getattr(config, "max_position_embeddings", None)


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

    # A multi-turn session GROWS. Each turn appends what the model generated
    # plus the next suffix, so the last turn is the longest, and it is the last
    # turn that has to fit the context window -- not the base prompt. A base
    # prompt that fills the window on its own leaves no room to have a second
    # turn at all: vLLM refused a max_model_len of 8224 against a 8192-token
    # window, and Djinn simply ran off the end.
    # Margin, not equality. The fixture is tokenised with
    # add_special_tokens=False, but a serving path may still prepend BOS
    # (Llama-3 prepends <|begin_of_text|>), and a plan that fits the window
    # exactly overflows on the first extra token -- after the last turn of the
    # longest cell, which is the most expensive possible place to find out.
    MARGIN = 16
    context = _context_limit(fixture["model"], fixture["revision"])
    turns, grew = spec["workload"]["turns"], (
        spec["workload"]["generated_tokens"] + fixture["suffix_tokens"])
    longest = fixture["prompt_tokens"] + turns * grew
    if context is not None and longest > context - MARGIN:
        raise SystemExit(
            f"the last turn would be {longest} tokens against a {context}-token "
            f"window: {fixture['prompt_tokens']} prompt + {turns} turns x "
            f"({spec['workload']['generated_tokens']} generated + "
            f"{fixture['suffix_tokens']} suffix). Rebuild the fixture with at "
            f"most {context - MARGIN - turns * grew} prompt tokens "
            f"(a {MARGIN}-token margin is reserved for a serving path that "
            f"prepends BOS).")
    # NOT in `workload`: it is a dataclass of the parameters the arms agree on,
    # and its identity() is what proves two arms ran the same thing. Adding a
    # derived field would change that identity and make old cells incomparable
    # for no reason.
    context_note = {"limit": context, "longest_turn_tokens": longest,
                    "margin_tokens": MARGIN,
                    "headroom_tokens": None if context is None else context - longest}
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
        "context": context_note,
        "budget": dict(spec["budget"]),
        "arms": [
            # The lease must outlast the dormancy it is leased across. Djinn's
            # default is 300 s, which is shorter than the T=600 and T=3600 this
            # design sweeps, so a dormant session would outlive its own lease
            # and COMPUTE would answer lease_expired rather than resume.
            {"arm": "djinn_declared", "python": DJINN_PY,
             "host_swap_pool_gb": HOST_TIER_GB,
             "lease_timeout_seconds": max(300.0, 4.0 * spec["workload"]["think_seconds"])},
            # B: vLLM as it ships -- prefix caching, no host tier.
            {"arm": "vllm_apc", "python": VLLM_PY, "gpu_memory_utilization": 0.9},
            # B': the same engine with a host KV tier of the size Djinn was
            # given. Without this arm, any capacity difference is explained by
            # one system having 96 GB of host memory and the other none.
            {"arm": "vllm_kv_lmcache", "python": VLLM_PY, "connector": "lmcache",
             "gpu_memory_utilization": 0.9, "host_tier_gb": HOST_TIER_GB},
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
