"""Build this experiment's own prompt fixture, for the model the DESIGN chose.

The B1 fixture is synthetic repeated text tokenised for Qwen2.5-7B. Reusing it
here would inherit no validity -- it was frozen for a different contract -- and
it would silently pick the model, which decides the experiment's operating
point: KV per session sets where vLLM's eviction knee falls, and hence how many
sessions every cell must reach before the regime under test even begins.

The model is not free to choose. Djinn's KV-continuation adapter
(server/continuation_executor.py SuffixAdapter) accepts exactly
{gpt2: GPT2LMHeadModel, llama: LlamaForCausalLM, opt: OPTForCausalLM} on
transformers 4.44.2, with eager attention and no tensor parallelism. A model
outside that set is REFUSED, so the session never resumes onto prior state and
the experiment measures nothing -- which is what Mistral-7B did here: it is
model_type "mistral", it was refused, every turn re-prefilled the whole prompt,
and the second turn died allocating 16 GiB of eager attention. Mistral's
exclusion is not an oversight either: sliding_window=4096 means KV reuse across
a longer prompt has different semantics than the dense-attention adapters.

Llama-3-8B keeps the design's operating point -- 8 GQA KV heads, 8192 context,
no sliding window, 1.00 GiB of KV per full-length session -- while being a
model the continuation path actually accepts.

So the fixture is built for the design, not the design for the fixture. The text
is deterministic and the construction is recorded, which is what reproducibility
actually requires -- not inheriting someone else's frozen file.

  python -m ...dormancy.make_fixture <out.json> [model] [revision] [prompt_tokens]
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

# NousResearch's mirror of Meta-Llama-3-8B: Meta's own repo is gated to an
# authorised list this account is not on. Same architecture and geometry; the
# revision is pinned so the fixture names exactly what it was built from.
MODEL = "NousResearch/Meta-Llama-3-8B"
REVISION = "315b20096dc791d381d514deb5f8bd9c8d6d3061"

# The architectures SuffixAdapter will accept. Checked here so a fixture can
# never be built for a model the continuation path would refuse at run time.
SUPPORTED_ARCHITECTURES = {"GPT2LMHeadModel", "LlamaForCausalLM", "OPTForCausalLM"}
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


def build(out: Path, model: str = MODEL, revision: str = REVISION,
          prompt_tokens: int = PROMPT_TOKENS) -> dict:
    import transformers

    # Refuse at fixture-build time, not three hours into a pilot. A model the
    # continuation adapter rejects cannot resume onto prior state, so every
    # reuse measurement would be an unknown and the experiment would report
    # nothing while appearing to run.
    config = transformers.AutoConfig.from_pretrained(
        model, revision=revision, local_files_only=True)
    architectures = set(getattr(config, "architectures", None) or ())
    if not architectures & SUPPORTED_ARCHITECTURES:
        raise SystemExit(
            f"{model} is {sorted(architectures) or 'of unknown architecture'}; the KV "
            f"continuation adapter accepts only {sorted(SUPPORTED_ARCHITECTURES)}. "
            f"A fixture for it would measure no state survival at all.")
    if getattr(config, "sliding_window", None):
        raise SystemExit(
            f"{model} uses sliding-window attention (window "
            f"{config.sliding_window}); KV reuse across a longer prompt does not "
            f"mean what this experiment needs it to mean.")

    tok = transformers.AutoTokenizer.from_pretrained(
        model, revision=revision, local_files_only=True)
    ids = tok(source_text(), add_special_tokens=False)["input_ids"]
    if len(ids) < prompt_tokens + SUFFIX_TOKENS:
        raise SystemExit(f"source text produced only {len(ids)} tokens; lengthen it")
    prompt_ids = ids[:prompt_tokens]
    suffix_ids = ids[prompt_tokens:prompt_tokens + SUFFIX_TOKENS]
    vocab = max(tok.vocab_size, getattr(config, "vocab_size", 0))
    if max(prompt_ids + suffix_ids) >= vocab:
        raise SystemExit("tokenizer produced an out-of-vocabulary id")

    fixture = dict(
        schema="dormancy-fixture/1", model=model, revision=revision,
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
    if not 2 <= len(argv) <= 5:
        print(__doc__)
        return 2
    model = argv[2] if len(argv) > 2 else MODEL
    revision = argv[3] if len(argv) > 3 else REVISION
    tokens = int(argv[4]) if len(argv) > 4 else PROMPT_TOKENS
    fixture = build(Path(argv[1]).resolve(), model, revision, tokens)
    print(json.dumps({k: v for k, v in fixture.items()
                      if k not in ("prompt_ids", "suffix_ids")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
