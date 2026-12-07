"""Reading traces (SPEC 'Trace schema') and helpers every runner shares."""
import hashlib
import json
import functools
import random


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_trace(path):
    """-> (header, tenants {id: tenant line}, units {id: [turn/step lines in order]})."""
    rows = read_jsonl(path)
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
    """Deterministic placeholder token ids when the trace carries no real-text ids."""
    return list(_synth_ids(str(seed), int(n), int(vocab)))


@functools.lru_cache(maxsize=1024)
def _synth_ids(seed, n, vocab):
    # Memoized: a tenant's prefix is regenerated on every step otherwise
    # (cpuprof_a40: ~1.9 ms per 7k-token step, half of the client loop's CPU).
    rng = random.Random(f"ids-{seed}")
    hi = max(4, vocab - 1)
    return tuple(rng.randrange(3, hi) for _ in range(n))


def context_ids(tenant, vocab):
    """Initial context (agents) or persistent prefix (stateful tensor tenants) as token ids."""
    n = tenant["context_tokens"]
    ids = tenant.get("context_token_ids")
    if ids:
        return list(ids[:n])
    key = f"shared-{tenant['prefix_group']}" if "prefix_group" in tenant else tenant["rng_seed"]
    return synth_ids(f"{key}-ctx", n, vocab)


def unit_ids(tenant, unit, vocab):
    """New input ids of a turn (new_input_tokens) or a tensor step (input_tokens)."""
    n = unit["new_input_tokens"] if unit["kind"] == "turn" else unit["input_tokens"]
    ids = unit.get("input_token_ids")
    idx = unit["turn"] if unit["kind"] == "turn" else unit["step"]
    return list(ids[:n]) if ids else synth_ids(f"{tenant['rng_seed']}-{unit['kind']}-{idx}", n, vocab)


def clamp_ids(ids, vocab):
    """Real-text ids of one model family stay valid on a smaller (test) vocabulary."""
    return [i % vocab for i in ids]


def turn_prompt(history, tenant, line, index, vocab):
    """Token ids of an agent turn's whole prompt, shared by every stateful-agent runner: the conversation
    so far (cut or padded to the trace's context_before_tokens: compaction, or a failed earlier turn) plus
    the new input. history=None means the first turn (initial context)."""
    hist = history if history is not None else clamp_ids(context_ids(tenant, vocab), vocab)
    want = line.get("context_before_tokens", len(hist))
    if len(hist) >= want:
        hist = hist[:want]
    else:
        hist = hist + synth_ids(f"{tenant['rng_seed']}-pad-{index}", want - len(hist), vocab)
    return hist + clamp_ids(unit_ids(tenant, line, vocab), vocab)
