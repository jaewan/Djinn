"""Build this experiment's own prompt fixture, for the model the DESIGN chose.

The B1 fixture is synthetic repeated text tokenised for Qwen2.5-7B. Reusing it
here would inherit no validity -- it was frozen for a different contract -- and
it would silently pick the model, which decides the experiment's operating
point: Qwen's 4 GQA heads give 0.470 GB of KV per session against Mistral's
1.074 GB, so vLLM's eviction knee moves from ~29 sessions to ~70 and every cell
costs more to reach the regime under test.

So the fixture is built for the design, not the design for the fixture. The text
is deterministic and the construction is recorded, which is what reproducibility
actually requires -- not inheriting someone else's frozen file.

  python -m ...dormancy.make_fixture <out.json>
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

MODEL = "mistralai/Mistral-7B-v0.1"
REVISION = "27d67f1b5f57dc0953326b2601d68371d40ea8da"
PROMPT_TOKENS = 8192
SUFFIX_TOKENS = 8


def source_text(paragraphs: int = 400) -> str:
    """Deterministic synthetic text, same shape as the B1 fixture's.

    Numbered sessions so the prefix is long, compressible by nothing, and
    identical on every machine.
    """
    lines = []
    for index in range(paragraphs):
        lines.append(
            f"Session {index}: this is a private research record.\n"
            "The shared library contains records of independent research sessions. "
            "Each record has a title, a date, and notes about completed work.")
    return "\n".join(lines)


def build(out: Path) -> dict:
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True)
    ids = tok(source_text(), add_special_tokens=False)["input_ids"]
    if len(ids) < PROMPT_TOKENS + SUFFIX_TOKENS:
        raise SystemExit(f"source text produced only {len(ids)} tokens; lengthen it")
    prompt_ids = ids[:PROMPT_TOKENS]
    suffix_ids = ids[PROMPT_TOKENS:PROMPT_TOKENS + SUFFIX_TOKENS]
    vocab = tok.vocab_size
    if max(prompt_ids + suffix_ids) >= vocab:
        raise SystemExit("tokenizer produced an out-of-vocabulary id")

    fixture = dict(
        schema="dormancy-fixture/1", model=MODEL, revision=REVISION,
        prompt_tokens=len(prompt_ids), suffix_tokens=len(suffix_ids),
        prompt_ids=prompt_ids, suffix_ids=suffix_ids,
        construction="tokenised from make_fixture.source_text(400) with "
                     "add_special_tokens=False; deterministic on any machine",
        text_sha256=hashlib.sha256(source_text().encode()).hexdigest(),
        ids_sha256=hashlib.sha256(
            json.dumps(prompt_ids, separators=(",", ":")).encode()).hexdigest())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, indent=2))
    return fixture


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    fixture = build(Path(argv[1]).resolve())
    print(json.dumps({k: v for k, v in fixture.items()
                      if k not in ("prompt_ids", "suffix_ids")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
