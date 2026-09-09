#!/usr/bin/env python3
"""
Plot Exp B results: (1) density bars (max sustained N per arm) and (2) the
memory ledger vs N (GPU peak-allocated + host pinned) per arm.

Usage:
    python plot_density.py <expB_*.json> [more.json ...] [--out fig_prefix]

Falls back to an ASCII summary if matplotlib is unavailable. Reads only the
MEASURED rows written by the harness; it invents nothing.
"""
import argparse
import json
import os
import sys


def load(paths):
    docs = []
    for p in paths:
        with open(p) as f:
            docs.append(json.load(f))
    return docs


def ascii_summary(doc):
    print("=" * 70)
    print("model=%s gpu=%s cap(MAX_SWAPPED)=%s"
          % (doc["config"]["model"], doc.get("gpu_name"),
             doc.get("max_swapped_sessions_cap")))
    print("summary:", json.dumps(doc.get("summary", {}), indent=2))
    print("%-8s %5s %5s %4s %12s %12s %12s %10s"
          % ("arm", "N", "W", "ok", "gpu_peak_MB", "gpu_free_MB",
             "hostpin_MB", "rP95_ms"))
    for r in doc.get("rows", []):
        print("%-8s %5s %5s %4s %12.0f %12.0f %12.0f %10.1f"
              % (r.get("arm"), r.get("N"), r.get("working_set"),
                 "OK" if r.get("ok") else "X",
                 r.get("gpu_peak_alloc_mb", -1), r.get("gpu_free_mb", -1),
                 r.get("host_pinned_peak_mb", -1), r.get("restore_p95_ms", -1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    docs = load(a.json)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        for d in docs:
            ascii_summary(d)
        print("\n(matplotlib unavailable -> ascii only)")
        return 0

    doc = docs[0]
    rows = doc.get("rows", [])
    arms = []
    for r in rows:
        if r.get("arm") not in arms:
            arms.append(r.get("arm"))
    colors = {"djinn": "#2b8cbe", "pinned": "#e6550d", "process": "#756bb1"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # (1) density bars
    summ = doc.get("summary", {})
    bar_arms = [a_ for a_ in arms if a_ in summ]
    vals = [summ[a_].get("max_sustained_N") or 0 for a_ in bar_arms]
    ax1.bar(bar_arms, vals, color=[colors.get(a_, "#999") for a_ in bar_arms])
    for i, v in enumerate(vals):
        ax1.text(i, v, str(v), ha="center", va="bottom")
    ax1.set_ylabel("max sustained concurrent sessions (N)")
    ax1.set_title("Session density (measured) - %s" % doc["config"]["model"])

    # (2) memory ledger vs N
    for a_ in arms:
        pts = [(r["N"], r.get("gpu_peak_alloc_mb", 0), r.get("host_pinned_peak_mb", 0), r.get("ok"))
               for r in rows if r.get("arm") == a_ and not r.get("refine")]
        pts.sort()
        if not pts:
            continue
        ns = [p[0] for p in pts]
        gpu = [p[1] for p in pts]
        host = [p[2] for p in pts]
        c = colors.get(a_, "#999")
        ax2.plot(ns, gpu, "-o", color=c, label="%s GPU peak" % a_, ms=3)
        if any(h > 0 for h in host):
            ax2.plot(ns, host, "--s", color=c, label="%s host pinned" % a_, ms=3, alpha=0.7)
    gt = doc.get("gpu_total_gb", 0) * 1024
    if gt:
        ax2.axhline(gt, color="k", ls=":", lw=1, label="GPU total (%.0f MB)" % gt)
    ax2.set_xlabel("concurrent sessions N")
    ax2.set_ylabel("memory (MB)")
    ax2.set_title("Memory ledger vs N (GPU VRAM + host pinned)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = a.out or os.path.splitext(a.json[0])[0]
    fig.savefig(out + ".png", dpi=140)
    print("wrote %s.png" % out)
    for d in docs:
        ascii_summary(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
