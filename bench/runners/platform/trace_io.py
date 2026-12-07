"""Trace reading and result-log helpers for the platform runners (SPEC formats).

Uses stream B1's reader (eval_harness_20261130/workload/trace.py) when it is
importable, so token ids are identical across runners; otherwise falls back
to a minimal reader with the same conventions (kept in sync by a test).
"""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2]

try:  # stream B1's shared reader (preferred: one id convention for all runners)
    if str(HARNESS) not in sys.path:
        sys.path.insert(0, str(HARNESS))
    from workload.trace import (load_trace, sha256, synth_ids, context_ids,  # noqa: F401
                                unit_ids, clamp_ids)
    READER = "workload.trace"
except Exception:  # pragma: no cover - exercised only when B1's module is absent
    READER = "runners.platform.trace_io(fallback)"

    def _read_jsonl(path):
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    def load_trace(path):
        rows = _read_jsonl(path)
        header = rows[0]
        assert header["kind"] == "header", "first trace line must be the header"
        tenants, units = {}, {}
        for r in rows[1:]:
            if r["kind"] == "tenant":
                tenants[r["tenant"]] = r
                units[r["tenant"]] = []
            elif r["kind"] in ("turn", "step"):
                units[r["tenant"]].append(r)
        for tid, us in units.items():
            key = "turn" if tenants[tid]["type"] == "agent" else "step"
            us.sort(key=lambda u: u[key])
        return header, tenants, units

    def synth_ids(seed, n, vocab):
        rng = random.Random(f"ids-{seed}")
        hi = max(4, vocab - 1)
        return [rng.randrange(3, hi) for _ in range(n)]

    def context_ids(tenant, vocab):
        n = tenant["context_tokens"]
        ids = tenant.get("context_token_ids")
        return list(ids[:n]) if ids else synth_ids(f"{tenant['rng_seed']}-ctx", n, vocab)

    def unit_ids(tenant, unit, vocab):
        n = unit["new_input_tokens"] if unit["kind"] == "turn" else unit["input_tokens"]
        ids = unit.get("input_token_ids")
        idx = unit["turn"] if unit["kind"] == "turn" else unit["step"]
        return list(ids[:n]) if ids else synth_ids(f"{tenant['rng_seed']}-{unit['kind']}-{idx}", n, vocab)

    def clamp_ids(ids, vocab):
        return [i % vocab for i in ids]


try:
    from workload.generate import int_seed  # B1's seed derivation (same patch values as other runners)
except Exception:  # pragma: no cover
    def int_seed(*parts):
        return int(hashlib.sha256("-".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def patch_value(tenant, step_index, n_positions, hidden):
    """Client-provided patch value: 0.01*randn [1, n, hidden], fp16, seeded per (tenant, step) exactly as
    runners/djinn/runner.py and runners/ndif_style/runner.py draw it (cast to the model dtype later)."""
    import torch
    g = torch.Generator().manual_seed(int_seed(tenant["rng_seed"], "patch", step_index) % (1 << 31))
    return (0.01 * torch.randn(1, n_positions, hidden, generator=g)).half()


def stateful_prefix(tenant, unit, vocab):
    """Persistent prefix of a stateful step: the tenant's context ids (as the Djinn/NDIF runners use)."""
    n = int(unit.get("stateful_prefix_tokens") or 0)
    if not n:
        return None
    return context_ids(tenant, vocab) if tenant.get("context_tokens") else prefix_ids(tenant, n, vocab)


def unit_index(unit):
    return unit["turn"] if unit["kind"] == "turn" else unit["step"]


def unit_pause(unit):
    """Gap between the previous unit's completion and this unit becoming ready."""
    return float(unit.get("pause_before_s", unit.get("think_before_s", 0.0)) or 0.0)


def prefix_ids(tenant, n, vocab):
    """Persistent prefix of a stateful tensor session: the tenant's context ids, length n."""
    ids = list(context_ids(dict(tenant, context_tokens=max(n, tenant.get("context_tokens", 0))), vocab))
    if len(ids) < n:
        ids += synth_ids(f"{tenant['rng_seed']}-prefix", n - len(ids), vocab)
    return ids[:n]


def unit_record(system, tenant, unit, ready, first=None, end=None, tokens_out=0, status="ok", detail="",
                diag=None):
    """One result-log line (SPEC 'Result log schema')."""
    rec = {"kind": unit["kind"], "system": system, "tenant": tenant, unit["kind"]: unit_index(unit),
           "ready": ready}
    if unit["kind"] == "turn":
        rec.update(first=first, end=end, tokens_out=tokens_out)
    else:
        rec.update(end=end)
    rec.update(status=status, detail=detail)
    if diag is not None:
        rec["diag"] = diag
    return rec


class JsonlWriter:
    """Append-only JSON lines, flushed per line (survives a crash of the writing process)."""

    def __init__(self, path, mode="a"):
        self.f = open(path, mode)

    def write(self, obj):
        self.f.write(json.dumps(obj) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def read_jsonl_tolerant(path):
    """Lines of a part file; a torn last line (writer killed mid-write) is ignored."""
    out = []
    if not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out
