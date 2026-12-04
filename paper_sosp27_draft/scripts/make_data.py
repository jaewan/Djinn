"""Figure/table data for the OSDI'27 paper, computed from sealed runs with the harness's own scorer.

Usage (CPU only): CUDA_VISIBLE_DEVICES='' python scripts/make_data.py
Writes data/*.csv and data/CHECK.txt. Every value comes from analysis.attainment.points() on the
results.jsonl files named below, judged against the isolated reference of the same model.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PS = HERE.parent
sys.path.insert(0, str(PS / "eval_harness_20261130"))
from analysis.attainment import load_run, points, references  # noqa: E402

GRID = [round(1.0 + 0.05 * i, 2) for i in range(81)]          # s = 1.00 .. 5.00

L3_REF = PS / "statetenant_20261130/i-cache/results.jsonl"
L7_REF = PS / "eval7b_20261201/i7-cache/results.jsonl"
ARMS_L3 = {  # 12 tenants, 24 GiB, seeds 1-3, integration d5c85e8
    "cache": [PS / "rep_20261201/s1-cachehost", PS / "sweep_20261201/s2-cachehost", PS / "rep_20261201/s3-cachehost"],
    "signals": [PS / "rep_20261201/s1-djinn", PS / "sweep_20261201/s2-djinn", PS / "rep_20261201/s3-djinn"],
    "never": [PS / "rep_20261201/s1-djinn-resident", PS / "sweep_20261201/s2-djinn-resident",
              PS / "rep_20261201/s3-djinn-resident"],
}
ARMS_L7 = {
    "cache": [PS / "eval7b_20261201/s7b-cachehost"],
    "signals": [PS / "eval7b_20261201/s7-djinn"],
    "never": [PS / "eval7b_20261201/s7-djinn-resident"],
}
SWEEP = {  # condition -> arm -> run
    "seed 2": {a: PS / f"sweep_20261201/s2-{x}" for a, x in (("cache", "cachehost"), ("signals", "djinn"),
                                                             ("never", "djinn-resident"))},
    "16 tenants": {a: PS / f"sweep_20261201/n16-{x}" for a, x in (("cache", "cachehost"), ("signals", "djinn"),
                                                                  ("never", "djinn-resident"))},
    "22 GiB": {a: PS / f"sweep_20261201/b22-{x}" for a, x in (("cache", "cachehost"), ("signals", "djinn"),
                                                              ("never", "djinn-resident"))},
}


def curve(run_dirs, ref_path, grid):
    """Attainment at each s, pooled over the given runs (one arm), against ref_path's reference."""
    ref = load_run(ref_path)
    refs = references([ref])
    ref_sys = ref["system"]
    runs = [load_run(d / "results.jsonl") for d in run_dirs]
    for r in runs:                       # one group per arm, whatever system name the runner used
        r["system"] = "arm"
    pts, missing = points(runs, refs, grid, reference_system=ref_sys)
    assert not missing, missing
    return {p["s"]: p for p in pts}


def write_cdf(name, arms, ref):
    curves = {a: curve(d, ref, GRID) for a, d in arms.items()}
    with open(HERE / "data" / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["s"] + list(arms))
        for s in GRID:
            w.writerow([s] + [round(100 * curves[a][s]["attainment"], 2) for a in arms])
    return curves


def main():
    (HERE / "data").mkdir(exist_ok=True)
    check = []
    for name, arms, ref in (("cdf_llama3", ARMS_L3, L3_REF), ("cdf_llama2", ARMS_L7, L7_REF)):
        c = write_cdf(name, arms, ref)
        for a in arms:
            for s in (1.5, 2.0, 3.0):
                p = c[a][s]
                check.append(f"{name} {a} s={s}: {100 * p['attainment']:.1f}% ({p['ok']}/{p['samples']}, "
                             f"Wilson [{100 * p['wilson_lo']:.1f}, {100 * p['wilson_hi']:.1f}])")
    # per-run table (seeds and sweep conditions)
    rows = []
    for label, arms in [("seed 1", {a: d[0] for a, d in ARMS_L3.items()}),
                        ("seed 3", {a: d[2] for a, d in ARMS_L3.items()})] + list(SWEEP.items()):
        row = [label]
        for a in ("cache", "signals", "never"):
            c = curve([arms[a]], L3_REF, [1.5, 2.0])
            row += [round(100 * c[1.5]["attainment"], 1), round(100 * c[2.0]["attainment"], 1)]
        rows.append(row)
    with open(HERE / "data" / "per_run.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "cache15", "cache2", "signals15", "signals2", "never15", "never2"])
        w.writerows(rows)
    check += [", ".join(map(str, r)) for r in rows]
    (HERE / "data" / "CHECK.txt").write_text("\n".join(check) + "\n")
    print("\n".join(check))


if __name__ == "__main__":
    main()
