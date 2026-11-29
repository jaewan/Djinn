"""One session, one process, one private copy of the model. Arm A's worker.

This is the parking lot the abstract is about: nothing is shared, so N sessions
cost N copies of the weights, and the arm is expected to fail by exhausting the
device long before it fails on latency. The worker is deliberately the most
favourable implementation of that baseline -- it owns its session outright, so
it keeps its KV cache resident forever and feeds only the tokens it has not
already absorbed. Anything less would be a strawman beaten on its
implementation rather than on its architecture.

Protocol: one JSON object per line on stdin, one per line on stdout. Line
oriented because the parent needs to distinguish "still loading", "ready",
"out of memory" and "answered" without a timeout heuristic.
"""

from __future__ import annotations

import json
import sys


def _emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> int:
    spec = json.loads(sys.stdin.readline())
    try:
        import torch
        import transformers

        dtype = getattr(torch, spec.get("dtype", "float16"))
        kwargs = {"torch_dtype": dtype}
        if spec.get("revision"):
            kwargs["revision"] = spec["revision"]
        model = transformers.AutoModelForCausalLM.from_pretrained(spec["model"], **kwargs)
        model = model.to("cuda").eval()
    except BaseException as exc:                      # OOM included, verbatim
        _emit({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    _emit({"ready": True, "device_bytes": int(torch.cuda.memory_allocated())})

    absorbed: list = []          # exactly the tokens this session's KV covers
    past = None

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
        except ValueError:
            continue
        if command.get("cmd") == "close":
            break
        if command.get("cmd") != "turn":
            _emit({"error": f"unknown command {command.get('cmd')!r}"})
            continue

        try:
            prompt = list(command["prompt_ids"])
            wanted = int(command.get("max_new_tokens", 32))
            # The driver hands every arm the whole conversation. A process that
            # owns its session already holds the prefix, so it feeds only what
            # is new -- and it knows exactly how much that is, with no
            # inference, because nothing else can have touched its cache.
            reused = bool(past is not None and prompt[:len(absorbed)] == absorbed)
            if not reused:
                past, absorbed = None, []
            feed = prompt[len(absorbed):] if reused else prompt

            generated = []
            with torch.no_grad():
                ids = torch.tensor([feed], device="cuda")
                for _ in range(wanted):
                    out = model(input_ids=ids, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                    generated.append(int(nxt.item()))
                    ids = nxt
            # The final token was never fed back, so its KV does not exist.
            absorbed = prompt + generated[:-1]
            _emit({"generated_ids": generated, "reused": reused,
                   "device_bytes": int(torch.cuda.memory_allocated())})
        except BaseException as exc:
            _emit({"error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
