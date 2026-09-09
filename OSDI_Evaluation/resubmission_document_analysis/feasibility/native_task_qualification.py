#!/usr/bin/env python3
"""Step 2 of the application-feasibility packet: can the model do the task at all?

NATIVE ONLY. No Djinn, no server, no parking. This answers a question that must
be settled before any comparison is meaningful: on this corpus, with this
checkpoint, does the model produce evidence-grounded answers that can be graded
without a judgement call? If it cannot, no amount of correct session machinery
makes the application claim work.

Grading is deliberately mechanical:
  answer_ok  a required substring, verified at fixture build time to appear
             verbatim in the cited document, is present in the model's answer
  cite_ok    the model names the correct doc_id
Both are exact string tests. Questions whose answer also appears in other
documents are recorded (`also_appears_in`) and their cite_ok is reported
separately, because for those the citation test is weaker.

It also records what the campaign configuration needs and cannot be guessed:
  * achieved output lengths (so an output cap can be chosen from data)
  * measured tool intervals (so idle time is measured, not assumed)
  * prompt/context token counts actually required

Everything timed here is CALIBRATION, not a performance result: single stream,
no comparator, no service objective.

    CUDA_VISIBLE_DEVICES=0 python native_task_qualification.py --out results.json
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


def retrieve(corpus, query, top_k=1):
    """The same term-overlap tool as the mechanics workload. Returns real text."""
    q = set(_WORD.findall(query.lower()))
    scored = []
    for d in corpus:
        overlap = len(q & set(_WORD.findall(d["text"].lower())))
        if overlap:
            scored.append((-overlap, d["doc_id"], d))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [d for _, _, d in scored[:top_k]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--doc-chars", type=int, default=6000,
                    help="cap per retrieved document, so context is bounded")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    corpus = json.loads((HERE / "corpus.json").read_text())["documents"]
    qs = json.loads((HERE / "questions.json").read_text())["questions"]

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]

    rows = []
    for q in qs:
        t0 = time.perf_counter()
        hits = retrieve(corpus, q["question"], top_k=1)
        tool_ms = (time.perf_counter() - t0) * 1000
        doc = hits[0]
        passage = doc["text"][:a.doc_chars]

        msgs = [
            {"role": "system",
             "content": "Answer only from the provided document. Quote the exact "
                        "value from the document. End with a line "
                        "'CITATION: <doc_id>'. If the document does not contain "
                        "the answer, say NOT_IN_DOCUMENT."},
            {"role": "user",
             "content": f"[doc_id: {doc['doc_id']}]\n{passage}\n\n"
                        f"Question: {q['question']}"},
        ]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=a.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        gen_ms = (time.perf_counter() - t1) * 1000

        new = out[0, ids.shape[1]:]
        text = tok.decode(new, skip_special_tokens=True)
        stopped_on_eos = bool(len(new) < a.max_new_tokens
                              or int(new[-1]) in eos_ids)
        answer_ok = any(e in text for e in q["expect_any"])
        cite_ok = q["cite"] in text
        rows.append({
            "qid": q["qid"], "retrieved": doc["doc_id"],
            "retrieval_correct": doc["doc_id"] == q["cite"],
            "answer_ok": answer_ok, "cite_ok": cite_ok,
            "answer_unique_to_cited_doc": not q.get("also_appears_in"),
            "prompt_tokens": int(ids.shape[1]),
            "generated_tokens": int(len(new)),
            "stopped_on_eos": stopped_on_eos,
            "tool_ms": round(tool_ms, 3), "generate_ms": round(gen_ms, 1),
            "answer_text": text.strip()[:400],
        })
        print(f"  {q['qid']}  retrieved={doc['doc_id']:10s} "
              f"{'RET-OK' if rows[-1]['retrieval_correct'] else 'RET-WRONG':9s} "
              f"ans={'Y' if answer_ok else 'n'} cite={'Y' if cite_ok else 'n'} "
              f"ctx={ids.shape[1]:5d} gen={len(new):3d} "
              f"{'eos' if stopped_on_eos else 'CAP'} {gen_ms:7.0f}ms")

    n = len(rows)
    grounded = sum(r["answer_ok"] for r in rows)
    cited = sum(r["cite_ok"] for r in rows)
    ret = sum(r["retrieval_correct"] for r in rows)
    uniq = [r for r in rows if r["answer_unique_to_cited_doc"]]
    summary = {
        "questions": n,
        "retrieval_correct": ret,
        "answer_grounded": grounded,
        "citation_correct": cited,
        "citation_correct_on_unambiguous_only": sum(r["cite_ok"] for r in uniq),
        "unambiguous_questions": len(uniq),
        "capped_not_eos": sum(1 for r in rows if not r["stopped_on_eos"]),
        "generated_tokens_min": min(r["generated_tokens"] for r in rows),
        "generated_tokens_median": sorted(r["generated_tokens"] for r in rows)[n // 2],
        "generated_tokens_max": max(r["generated_tokens"] for r in rows),
        "prompt_tokens_median": sorted(r["prompt_tokens"] for r in rows)[n // 2],
        "prompt_tokens_max": max(r["prompt_tokens"] for r in rows),
        "tool_ms_median": sorted(r["tool_ms"] for r in rows)[n // 2],
    }
    print("\n  " + json.dumps(summary))
    print("\n  CALIBRATION ONLY: single stream, no comparator, no service "
          "objective. Timings inform a proposed configuration; they are not a "
          "performance result and must not be reused as one.")
    if a.out:
        a.out.write_text(json.dumps(
            {"model": a.model, "revision": a.revision,
             "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
             "dtype": str(next(model.parameters()).dtype),
             "attn_impl": getattr(model.config, "_attn_implementation", "unspecified"),
             "max_new_tokens": a.max_new_tokens, "doc_chars": a.doc_chars,
             "summary": summary, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
