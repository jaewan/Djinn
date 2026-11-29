"""Decompose the E1 setup gap from E1's own artifact, corroborated by instrumented cells.

The native side comes from E1's recorded per-model timeline, NOT from measure.py's
`native` cells: those do a pageable `.to('cuda:0')` while E1's baseline loads and
then pins, so they are not the same operation and their numbers move with page
cache state. The public side is decomposed two ways -- E1's register/retire split,
and this tree's instrumented registration phases -- which must agree in magnitude
or the reduction refuses.

  python reduce.py <cells_dir> [e1_runs_dir]
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
E1_RUNS = ROOT / "artifacts/remaining_work_20260914/evaluation/e1/acquisition_v3/full200pilot/runs"
CORROBORATION_SLACK = 0.25       # instrumented vs E1 registration totals, fractional
RESIDUAL_SLACK = 0.05            # phases must claim >= 95 % of their own window


def require(condition, reason):
    if not condition:
        raise SystemExit("REFUSED: " + reason)


def e1_decomposition(runs: Path):
    native = json.loads((runs / "baseline" / "result.json").read_text())
    public = json.loads((runs / "reuse_image_0" / "result.json").read_text())
    n = dict(load=0.0, pin=0.0)
    for entry in native["setup"]:
        n["load"] += (entry["loaded_ns"] - entry["start_ns"]) / 1e9
        n["pin"] += (entry["pinned_ns"] - entry["loaded_ns"]) / 1e9
    p = dict(register=0.0, retire=0.0, per_model={})
    for entry in public["setup"]:
        register = (entry["registration_end_ns"] - entry["start_ns"]) / 1e9
        retire = (entry["end_ns"] - entry["registration_end_ns"]) / 1e9
        p["register"] += register
        p["retire"] += retire
        p["per_model"][entry["model"]] = (register, retire)
    n["window"] = (native["setup_finished_ns"] - native["setup_start_ns"]) / 1e9
    p["window"] = (public["setup_finished_ns"] - public["setup_start_ns"]) / 1e9
    return n, p


def instrumented(cells: Path):
    total = dict(register=0.0, digest=0.0, text_load=0.0, payload=0.0, other=0.0)
    rows = []
    for path in sorted(cells.glob("*_public.json")):
        record = json.loads(path.read_text())
        require(record.get("registered") is True, f"{record['model']}: cell did not register")
        require(not record.get("unterminated_phases"),
                f"{record['model']}: unterminated phases {record.get('unterminated_phases')}")
        window, residual = record["phase_total_ns"], record["phase_residual_ns"]
        require(residual / window <= RESIDUAL_SLACK,
                f"{record['model']}: phases claim only {100 * (1 - residual / window):.1f} % "
                "of their window; that is not a decomposition")
        phases = {p["phase"]: p["elapsed_ns"] / 1e9 for p in record["phases"]}
        row = dict(model=record["model"], payload=record["payload_bytes"] / 1e9,
                   register=record["setup_ns"] / 1e9, digest=phases.get("digest", 0.0),
                   text_load=phases.get("text_load", 0.0))
        row["other"] = row["register"] - row["digest"] - row["text_load"]
        rows.append(row)
        for key in ("register", "digest", "text_load", "payload", "other"):
            total[key] += row[key]
    return rows, total


def main(argv):
    cells = Path(argv[1]).resolve()
    runs = Path(argv[2]).resolve() if len(argv) > 2 else E1_RUNS
    require(runs.is_dir(), f"E1 runs not found at {runs}")
    native, public = e1_decomposition(runs)
    rows, total = instrumented(cells)
    require(rows, f"no *_public.json cells under {cells}")

    gap = public["window"] - native["window"]
    print(f"E1 setup windows: native {native['window']:.3f} s, public {public['window']:.3f} s, "
          f"gap {gap:.3f} s\n")
    print(f"  native  load            {native['load']:8.3f} s")
    print(f"  native  pin             {native['pin']:8.3f} s")
    print(f"  public  register        {public['register']:8.3f} s")
    print(f"  public  retire          {public['retire']:8.3f} s\n")
    delta_register = public["register"] - (native["load"] + native["pin"])
    print(f"  register - (load+pin)   {delta_register:+8.3f} s   {100 * delta_register / gap:5.1f} % of the gap")
    print(f"  retire   - (nothing)    {public['retire']:+8.3f} s   {100 * public['retire'] / gap:5.1f} % of the gap")

    print(f"\nInstrumented registration in this tree ({len(rows)} models, no capacity pressure):")
    print(f"  {'model':>10} {'payload GB':>11} {'register':>9} {'digest':>9} {'GB/s':>6} {'text_load':>10} {'other':>7}")
    for row in rows:
        rate = row["payload"] / row["digest"] if row["digest"] else 0.0
        print(f"  {row['model']:>10} {row['payload']:11.2f} {row['register']:9.3f} "
              f"{row['digest']:9.3f} {rate:6.2f} {row['text_load']:10.3f} {row['other']:7.3f}")
    print(f"  {'TOTAL':>10} {total['payload']:11.2f} {total['register']:9.3f} "
          f"{total['digest']:9.3f} {total['payload'] / total['digest']:6.2f} "
          f"{total['text_load']:10.3f} {total['other']:7.3f}")
    # The digest exceeding the whole gap is the finding, not an inconsistency:
    # the baseline spends about as long page-locking these bytes as Djinn spends
    # hashing them, so the verification is very nearly free against that baseline.
    print(f"  digest is {100 * total['digest'] / total['register']:.1f} % of registration "
          f"({total['digest']:.1f} s) -- MORE than the entire {gap:.1f} s gap, because the "
          f"baseline's pin costs {native['pin']:.1f} s at {total['payload'] / native['pin']:.2f} GB/s "
          f"against the digest's {total['payload'] / total['digest']:.2f} GB/s")

    drift = abs(total["register"] - public["register"]) / public["register"]
    require(drift <= CORROBORATION_SLACK,
            f"instrumented registration {total['register']:.1f} s disagrees with E1's "
            f"{public['register']:.1f} s by {100 * drift:.0f} %; the two are not measuring the same work")
    print(f"\n  corroboration: instrumented {total['register']:.3f} s vs E1 {public['register']:.3f} s "
          f"({100 * drift:.1f} % apart, within {100 * CORROBORATION_SLACK:.0f} %)")
    worst = max(public["per_model"].items(), key=lambda kv: kv[1][1])
    print(f"  outlier: {worst[0]} retires in {worst[1][1]:.3f} s, "
          f"{worst[1][1] / min(v[1] for v in public['per_model'].values()):.1f}x the fastest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
