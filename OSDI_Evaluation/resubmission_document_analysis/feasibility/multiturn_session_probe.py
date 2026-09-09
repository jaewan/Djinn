#!/usr/bin/env python3
"""Does the selected workflow actually hold session state across a tool call?

The earlier native harness did NOT measure this. Each of its questions was
independent -- retrieve, prompt, generate -- so during retrieval there was no
established session and no live KV. Its 1.58 ms was a lookup latency, and using
it as "the idle interval of a session holding ~79 MiB" was a hypothesis stated
as a measurement.

This probe measures the real shape:

    turn 1 (answer from document A)
      -> KV now live: measured exactly, in bytes, from the cache tensors
      -> tool call for document B: measured in this context
    turn 2 (depends on turn 1's answer AND needs document B)

Design rules taken from review:
  * The follow-up must genuinely depend on earlier context and require new
    retrieved information. A follow-up answerable from document A alone would
    make the session state decorative.
  * No injected delay and no irrelevant padding. If the natural workflow has
    negligible residency opportunity, that is the finding.

NATIVE ONLY -- no Djinn, no server, no parking. This characterises the workload,
it does not evaluate the mechanism.

    CUDA_VISIBLE_DEVICES=0 python multiturn_session_probe.py --out probe.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
_WORD = re.compile(r"[a-z0-9]+")

# Each turn-2 question names something the model said in turn 1 AND asks for a
# value that exists only in the newly retrieved document.
CONVERSATIONS = [
    {
        "cid": "c1", "doc_a": "cotenancy", "doc_b": "slotfix",
        "q1": "What are the measured KV-restore-alone and weight-stream-alone "
              "rates, in GiB/s?",
        "q2": "You just gave two rates. In the ring described by the newly "
              "retrieved document, how many blocks stream, and which of those "
              "two rates applies to moving them?",
        "q2_needs_b": ["132"],
        "q2_needs_a_context": ["21.4", "21.5", "19.8", "19.9"],
    },
    {
        "cid": "c2", "doc_a": "isolation", "doc_b": "baseline",
        "q1": "Which function's close() failed to release VMU session arenas?",
        "q2": "For the function you just named, the newly retrieved baseline "
              "record pins an interpreter and a device. What Python version and "
              "what total device memory are recorded?",
        "q2_needs_b": ["3.11.0", "44.45"],
        "q2_needs_a_context": ["SessionManager", "close"],
    },
    {
        "cid": "c3", "doc_a": "review", "doc_b": "cotenancy",
        "q1": "What does the architecture review say about CUDA graph capture "
              "for streamed models?",
        "q2": "Given that limitation you just described, the newly retrieved "
              "co-tenancy record reports a concurrent-versus-sequential ratio. "
              "What is that ratio?",
        "q2_needs_b": ["1.0395", "3.5", "4.2"],
        "q2_needs_a_context": ["captur", "graph"],
    },
]


def retrieve(corpus, query, exclude=()):
    """Length-normalised term overlap.

    Raw overlap counts favour the longest document simply because it contains
    more distinct words: with the unnormalised score every one of these three
    conversations retrieved the 16.6 KB `baseline` record regardless of the
    query, so the follow-up could not depend on the document it was supposed to
    need. Dividing by the square root of the vocabulary size removes that bias
    without pretending this is a real retriever.
    """
    q = set(_WORD.findall(query.lower()))
    scored = []
    for d in corpus:
        if d["doc_id"] in exclude:
            continue
        terms = set(_WORD.findall(d["text"].lower()))
        ov = len(q & terms)
        if ov:
            scored.append((-ov / (len(terms) ** 0.5), d["doc_id"], d))
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored[0][2] if scored else None


def kv_bytes(past):
    """Exact live bytes of the cache, from the tensors themselves."""
    total, layers = 0, 0
    seq = None
    if past is None:
        return 0, 0, None
    it = past if isinstance(past, (list, tuple)) else getattr(past, "key_cache", [])
    if hasattr(past, "key_cache"):
        pairs = list(zip(past.key_cache, past.value_cache))
    else:
        pairs = [(l[0], l[1]) for l in it]
    for k, v in pairs:
        total += k.numel() * k.element_size() + v.numel() * v.element_size()
        layers += 1
        seq = k.shape[-2]
    return total, layers, seq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--doc-chars", type=int, default=6000)
    ap.add_argument("--restore-gibs", type=float, default=19.9,
                    help="measured elsewhere; used only to ESTIMATE movement")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    corpus = json.loads((HERE / "corpus.json").read_text())["documents"]
    by_id = {d["doc_id"]: d for d in corpus}
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, torch_dtype=torch.bfloat16).cuda().eval()

    def gen(ids, past=None):
        out_ids, cur = [], ids
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        with torch.no_grad():
            for _ in range(a.max_new_tokens):
                o = model(input_ids=cur, past_key_values=past, use_cache=True,
                          return_dict=True)
                past = o.past_key_values
                nxt = o.logits[:, -1:, :].argmax(-1)
                out_ids.append(int(nxt))
                if int(nxt) in eos:
                    break
                cur = nxt
        return out_ids, past

    rows = []
    for c in CONVERSATIONS:
        doc_a = by_id[c["doc_a"]]
        msgs = [
            {"role": "system",
             "content": "Answer only from the documents provided in this "
                        "conversation. Quote exact values."},
            {"role": "user",
             "content": f"[doc_id: {doc_a['doc_id']}]\n{doc_a['text'][:a.doc_chars]}"
                        f"\n\nQuestion: {c['q1']}"},
        ]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").cuda()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        g1, past = gen(ids)
        torch.cuda.synchronize(); turn1_ms = (time.perf_counter() - t0) * 1000
        a1 = tok.decode(g1, skip_special_tokens=True)

        # THE measurement: live session state at the moment the tool would start.
        kvb, layers, seq = kv_bytes(past)

        torch.cuda.synchronize(); t1 = time.perf_counter()
        doc_b = retrieve(corpus, c["q2"], exclude=(c["doc_a"],))
        tool_ms = (time.perf_counter() - t1) * 1000

        follow = tok.apply_chat_template(
            [{"role": "user",
              "content": f"[doc_id: {doc_b['doc_id']}]\n{doc_b['text'][:a.doc_chars]}"
                         f"\n\n{c['q2']}"}],
            add_generation_prompt=True, return_tensors="pt").cuda()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        g2, past2 = gen(follow, past)
        torch.cuda.synchronize(); turn2_ms = (time.perf_counter() - t2) * 1000
        a2 = tok.decode(g2, skip_special_tokens=True)
        kvb2, _, seq2 = kv_bytes(past2)

        used_b = any(s in a2 for s in c["q2_needs_b"])
        used_a = any(s.lower() in a2.lower() for s in c["q2_needs_a_context"])

        # ABLATION -- the real test of whether the session state matters.
        # Keyword echo is a weak proxy: a model can depend on prior context
        # without restating it, and can restate it without depending on it. Run
        # the identical follow-up with the session KV WITHHELD. If the answer is
        # unchanged, the retained state was decorative for this turn, whatever
        # the wording suggests.
        torch.cuda.synchronize()
        g2_noctx, _ = gen(follow, None)
        a2_noctx = tok.decode(g2_noctx, skip_special_tokens=True)
        context_changed_answer = (g2 != g2_noctx)
        move_ms = kvb / (a.restore_gibs * 1024**3) * 1000
        rows.append({
            "cid": c["cid"], "doc_a": c["doc_a"], "doc_b_retrieved": doc_b["doc_id"],
            "turn1_prompt_tokens": int(ids.shape[1]),
            "turn1_generated": len(g1), "turn1_ms": round(turn1_ms, 1),
            "kv_bytes_at_tool_call": kvb, "kv_mib_at_tool_call": round(kvb/1024**2, 1),
            "kv_layers": layers, "kv_seq_len": int(seq) if seq else None,
            "tool_ms_in_session": round(tool_ms, 3),
            "turn2_prompt_tokens": int(follow.shape[1]),
            "turn2_generated": len(g2), "turn2_ms": round(turn2_ms, 1),
            "kv_mib_after_turn2": round(kvb2/1024**2, 1),
            "followup_used_new_doc": used_b,
            "followup_echoed_turn1_keywords": used_a,
            "context_changed_answer": context_changed_answer,
            "answer2_without_session_context": a2_noctx.strip()[:300],
            "estimated_park_restore_ms": round(2*move_ms, 2),
            "idle_over_movement_ratio": round(tool_ms/(2*move_ms), 4),
            "answer1": a1.strip()[:200], "answer2": a2.strip()[:300],
        })
        r = rows[-1]
        print(f"  {c['cid']}: KV at tool call {r['kv_mib_at_tool_call']:6.1f} MiB "
              f"(seq {r['kv_seq_len']}) | tool {r['tool_ms_in_session']:6.2f} ms | "
              f"est. park+restore {r['estimated_park_restore_ms']:6.1f} ms | "
              f"ratio {r['idle_over_movement_ratio']:.4f}")
        print(f"        used new doc={used_b} | session KV changed the answer="
              f"{context_changed_answer}"
              f"{'  <- state was DECORATIVE for this turn' if not context_changed_answer else ''}")

    out = {"model": a.model, "revision": a.revision,
           "device": torch.cuda.get_device_name(0),
           "dtype": str(next(model.parameters()).dtype),
           "restore_gibs_assumed": a.restore_gibs,
           "caveat": ("park/restore is ESTIMATED from a bandwidth measured "
                      "elsewhere, assumes symmetric transfer, and excludes "
                      "allocation, control and queueing costs. It is not a "
                      "measured Qwen park/restore time."),
           "rows": rows}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
