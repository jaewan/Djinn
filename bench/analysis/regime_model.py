"""Predicted unloaded step latency per arm and link: where server-held state should pay.

Usage: python -m analysis.regime_model [--mbps 0 10000 1000 100] [--span 1 4 8 32] [--slo 1.5 2 3]

A prediction aid, written before runs (not evidence). One tenant, no queueing: the
loaded sweep must still be run. Arms (activation patching on a kept prefix):
- djinn-stored: restore the prefix KV, then a probe that patches from captures the
  worker holds. Critical path: COMPUTE on a new connection (handshake + request) + probe =
  3 round trips; ids up, logits down.
- stateless-inline (B1): a stateless service with a host prefix cache; the client sends
  its clean activations for the patched layers with each step. 1 round trip.
- stateless-recompute: the same service recomputes the clean run (two forwards).
Defaults are measured on the A40 with Llama-3-8B (patchcache_20261202, nsweep_20261206,
djinn_overhead_fixes_20261206): forward 0.182 s for 512 new tokens on a resident 7,168-token
prefix; restore 0.94 GB at 22.6 GB/s pinned; Djinn RPC + protocol ~17 ms on loopback.
mbps 0 means loopback (bytes cost ~nothing). The link is ideal (no TCP effects).
Assumption: every arm restores the prefix KV from host on each step (true when tenants
outnumber what the device cache holds, the H2 setting); with a device-cache hit the stateless
arms save ~0.04 s. The stateless arms send prefix + new ids each step (a stateless client
sends the whole prompt); Djinn sends only the new ids.
"""
import argparse
import json


def wire_seconds(nbytes, mbps, latency_ms=0.0):
    return (0.0 if mbps <= 0 else nbytes * 8 / (mbps * 1e6)) + latency_ms / 1e3


def predict(span, mbps, *, latency_ms=0.1, n=512, prefix_tokens=7168, hidden=4096, layers=32, vocab=128256, esize=2,
            forward_s=0.182, kv_bytes=0.94e9, h2d_gbps=22.6, djinn_overhead_s=0.017, ref_s=0.182):
    restore = kv_bytes / (h2d_gbps * 1e9)
    ids, logits = 8 * n, vocab * esize
    prompt_ids = 8 * (n + prefix_tokens)        # what a stateless client sends
    patch = span * n * hidden * esize
    djinn = (forward_s + restore + djinn_overhead_s
             + 3 * wire_seconds(0, mbps, 2 * latency_ms)   # COMPUTE (new connection: handshake) + probe
             + wire_seconds(ids, mbps) + wire_seconds(logits, mbps))
    inline = (forward_s + restore + wire_seconds(0, mbps, 2 * latency_ms)
              + wire_seconds(prompt_ids + patch, mbps) + wire_seconds(logits, mbps))
    recompute = (2 * forward_s + restore + wire_seconds(0, mbps, 2 * latency_ms)
                 + wire_seconds(prompt_ids, mbps) + wire_seconds(logits, mbps))
    clean_download = wire_seconds(layers * n * hidden * esize, mbps)   # inline only, once per tenant
    return {"span": span, "mbps": mbps, "patch_mib": round(patch / (1 << 20), 1), "ref_s": ref_s,
            "djinn_stored_s": round(djinn, 3), "stateless_inline_s": round(inline, 3),
            "stateless_recompute_s": round(recompute, 3), "inline_clean_download_s": round(clean_download, 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbps", type=float, nargs="+", default=[0, 10000, 1000, 100])
    ap.add_argument("--span", type=int, nargs="+", default=[1, 4, 8, 32])
    ap.add_argument("--slo", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--latency-ms", type=float, default=0.1, help="one-way")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = [predict(s, m, latency_ms=a.latency_ms) for m in a.mbps for s in a.span]
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    arms = ("djinn_stored_s", "stateless_inline_s", "stateless_recompute_s")
    print("unloaded step latency (s), and the SLOs (x ref) each arm meets; one tenant, no queueing")
    print(f"{'link':>9} {'span':>4} {'MiB up':>7} | " + " | ".join(f"{x[:-2]:>22}" for x in arms))
    for r in rows:
        cells = []
        for arm in arms:
            t = r[arm]
            met = ",".join(f"{s:g}x" for s in a.slo if t <= s * r["ref_s"]) or "-"
            cells.append(f"{t:7.3f} {met:>14}")
        link = "loopback" if r["mbps"] <= 0 else f"{r['mbps']:g}Mb"
        print(f"{link:>9} {r['span']:>4} {r['patch_mib']:>7} | " + " | ".join(f"{c:>22}" for c in cells))


if __name__ == "__main__":
    main()
