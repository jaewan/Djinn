"""Historical Run F/G latency and reported-completion plots, NOT goodput.

R6 correction (2026-09-06): n - n_failed does not apply the SLO or an output
oracle, and N is a cohort size, not an arrival rate. The historical filename is
retained for compatibility. --slo-ms changes the reference line only. For a
report-level re-reduction with explicit limits, see
OSDI_Evaluation/resubmission_replay/reconcile.py. No new measurement occurs here.

Stitches the valid subset of each Run F directory per
artifacts/asplos/RESULTS_INDEX.md (excluding the two known-bad cohorts:
fleet_fanout_staggered_v3 N=56/64 and fleet_fanout_staggered_v4 N=64, both
superseded by fleet_fanout_crossover_v5) plus the full discard_sweep (Run G).

Usage: python scripts/asplos_goodput_vs_load_plot.py [--out PATH.png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "asplos"

# (directory, arm, set-of-valid-N) -- exactly RESULTS_INDEX.md's "Source of
# record" table for Run F, plus discard_sweep (Run G) in full.
SOURCES = [
    ("fleet_fanout_staggered_v2", "djinn", {16, 24, 32, 40, 48}),
    ("fleet_fanout_staggered_v2", "pinned", {16, 24, 32, 40, 48}),
    ("fleet_fanout_staggered_v3", "djinn", {40, 48}),      # 56, 64 excluded: known-bad
    ("fleet_fanout_staggered_v3", "pinned", {40, 48}),
    ("fleet_fanout_staggered_v4", "djinn", {56}),          # 64 excluded: known-bad
    ("fleet_fanout_staggered_v4", "pinned", {56}),
    ("fleet_fanout_crossover_v5", "djinn", {64, 80, 96, 112, 128}),
    ("fleet_fanout_crossover_v5", "pinned", {64, 80, 96, 112, 128}),
    ("discard_sweep", "discard", set(range(16, 129))),  # all N in that sweep
]


def load_points():
    points = {}  # arm -> {n: cohort_dict}
    for directory, arm, valid_ns in SOURCES:
        summary = json.loads((ARTIFACTS / directory / "summary.json").read_text())
        for cohort in summary["cohorts"]:
            if cohort["arm"] != arm or cohort["n"] not in valid_ns:
                continue
            points.setdefault(arm, {})[cohort["n"]] = cohort
    return points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ARTIFACTS / "goodput_vs_load.png"))
    ap.add_argument("--slo-ms", type=float, default=30000.0)
    args = ap.parse_args()

    points = load_points()
    colors = {"djinn": "#1a6fb0", "pinned": "#c1440e", "discard": "#7a7a7a"}
    markers = {"djinn": "o", "pinned": "s", "discard": "^"}
    labels = {"djinn": "djinn (proactive parking)", "pinned": "pinned (never parks)",
              "discard": "discard (InferCept-Discard simulation)"}

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(7.2, 7.6), sharex=True)

    # --- Top panel: p95 recorded turn latency vs. cohort size ---
    for arm in ("pinned", "djinn", "discard"):
        if arm not in points:
            continue
        ns = sorted(points[arm].keys())
        lat = [points[arm][n].get("turn_p95_ms") for n in ns]
        ns_lat = [n for n, l in zip(ns, lat) if l is not None]
        lat = [l for l in lat if l is not None]
        ax_top.plot(ns_lat, lat, marker=markers[arm], color=colors[arm],
                    label=labels[arm], linewidth=1.6, markersize=5)
    ax_top.axhline(args.slo_ms, color="black", linestyle="--", linewidth=1.1,
                    label=f"SLO ({args.slo_ms/1000:.0f} s)")
    ax_top.set_ylabel("p95 turn latency (ms)")
    ax_top.set_yscale("log")
    ax_top.set_title("Historical turn latency vs. cohort size")
    ax_top.legend(fontsize=8, loc="upper left")
    ax_top.grid(alpha=0.25)

    # --- Bottom panel: reported completions, without SLO or correctness qualification ---
    for arm in ("pinned", "djinn", "discard"):
        if arm not in points:
            continue
        ns = sorted(points[arm].keys())
        completed = [n - points[arm][n]["n_failed"] for n in ns]
        ax_bot.plot(ns, completed, marker=markers[arm], color=colors[arm],
                    label=labels[arm], linewidth=1.6, markersize=5)
    all_ns = sorted({n for arm_pts in points.values() for n in arm_pts})
    ax_bot.plot(all_ns, all_ns, color="black", linestyle=":", linewidth=1.0,
                label="all N clients reported completion")
    ax_bot.set_xlabel("cohort size N (concurrent client processes)")
    ax_bot.set_ylabel("reported completed clients (ignores SLO and correctness)")
    ax_bot.legend(fontsize=8, loc="upper left")
    ax_bot.grid(alpha=0.25)

    # Mark the host-pool-gb transition (64 GB -> 128 GB at the v3/v4 -> v5
    # boundary, N=56 -> N=64) on both panels -- SS4b item 2's confound,
    # visible rather than hidden.
    for ax in (ax_top, ax_bot):
        ax.axvline(60, color="#999999", linestyle=":", linewidth=1.0)
    ax_top.annotate("host-pool-gb: 64→128 GB here\n(§4b item 2 confound)",
                     xy=(60, 1), xycoords=("data", "axes fraction"),
                     xytext=(63, 0.30), textcoords=("data", "axes fraction"),
                     fontsize=7.5, color="#666666")

    fig.suptitle("Historical Run F/G: latency and reported completions\n"
                  "(not deadline-qualified goodput; no application-quality oracle)",
                  fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
