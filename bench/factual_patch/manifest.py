"""Freeze literal prompts, checkpoint bytes, tokenizer boundaries and decision rules."""
import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from workload.models import model_path

FACTS = {
    "Australia": "Canberra", "Austria": "Vienna", "Belgium": "Brussels", "Canada": "Ottawa",
    "Chile": "Santiago", "China": "Beijing", "Denmark": "Copenhagen", "Egypt": "Cairo",
    "Finland": "Helsinki", "France": "Paris", "Germany": "Berlin", "Greece": "Athens",
    "Hungary": "Budapest", "Ireland": "Dublin", "Italy": "Rome", "Japan": "Tokyo",
    "Kenya": "Nairobi", "Norway": "Oslo", "Peru": "Lima", "Poland": "Warsaw",
    "Portugal": "Lisbon", "Spain": "Madrid", "Sweden": "Stockholm", "Thailand": "Bangkok",
}
PASSAGE = (
    "The notebook lay open on a wooden desk. A pencil rested beside a folded sheet of paper. "
    "Light from the window moved slowly across the floor. The room was quiet. "
    "The observer marked a line on the page, checked the clock, and continued reading.\n\n"
)
COARSE = (4, 12, 20, 28)
PREFIX_TOKENS = 7168


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    """Publish only complete JSON, including on interruption."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def freeze(out, snapshot):
    root = Path(snapshot)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    # Use an exact token budget. End on a newline, verifying whole-prompt tokenization below.
    block = encode(PASSAGE * 200)
    prefix = [tok.bos_token_id] + block[:PREFIX_TOKENS - 2] + encode("\n")
    assert len(prefix) == PREFIX_TOKENS
    prefix_text = tok.decode(prefix[1:], clean_up_tokenization_spaces=False)
    contexts = {"short": {"ids": [tok.bos_token_id], "text": ""},
                "long": {"ids": prefix, "text": prefix_text}}
    rows = {}
    for country, capital in sorted(FACTS.items()):
        prompt = f"The capital of {country} is"
        suffix = encode(prompt)
        pos = len(encode("The capital of"))
        answer = encode(" " + capital)
        if (len(answer) != 1 or encode(" " + country) != [suffix[pos]]
                or suffix != encode("The capital of") + [suffix[pos]] + encode(" is")
                or encode(prompt + " " + capital) != suffix + answer):
            raise ValueError(f"token boundary changed for {country}")
        for context in contexts.values():
            if [tok.bos_token_id] + encode(context["text"] + prompt) != context["ids"] + suffix:
                raise ValueError(f"prefix boundary changed for {country}")
        rows[country] = dict(capital=capital, prompt=prompt, ids=suffix,
                             subject=pos, answer=answer[0])
    assert len(rows) == len({row["answer"] for row in rows.values()}) == 24
    files = sorted([*root.glob("*.json"), *root.glob("*.safetensors")])
    if not any(p.suffix == ".safetensors" for p in files):
        raise FileNotFoundError("missing checkpoint shards")
    data = dict(schema=1, model="llama3-8b", revision=root.name,
                sha256={p.name: file_hash(p) for p in files}, contexts=contexts, facts=rows,
                coarse=list(COARSE), layers=32, min_margin=1.0, minimum_countries=12,
                gate="At least 2/3 of distinct donors have an effect >= 1 at an interior layer.",
                effect="(patched donor logit - patched recipient logit) - unpatched recipient margin")
    write_json(out, data)


def directed_pairs(scores, minimum):
    """Prune countries failing recall against a ring neighbor, then freeze both directions."""
    names = sorted(scores)
    while len(names) >= 3:
        keep = []
        for i, name in enumerate(names):
            neighbors = [names[i-1], names[(i+1) % len(names)]]
            if all(scores[name][name] - scores[name][n] >= minimum for n in neighbors):
                keep.append(name)
        if names == keep:
            return [(a, b) for i, name in enumerate(names)
                    for a, b in ((name, names[(i+1) % len(names)]),
                                 (names[(i+1) % len(names)], name))]
        names = keep
    return []


def next_donor(eligible, donor, recipient):
    names = sorted(eligible)
    i = names.index(donor)
    return next(names[(i+k) % len(names)] for k in range(1, len(names))
                if names[(i+k) % len(names)] != recipient)


def choose_layer(margins):
    return max(COARSE, key=lambda layer: (margins[layer], -layer))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--snapshot", default=model_path("llama3-8b"))
    args = ap.parse_args()
    freeze(args.out, args.snapshot)
