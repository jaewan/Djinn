"""Compare a re-prepared E1 run against the recorded one, setup phase by phase.

Both runs execute the same experiment -- identical trace, models, dtype, budgets
and worker environment -- against different source. Differences are therefore
attributable to source or to run-to-run variation, not to the contract.

  python compare_runs.py <recorded_runs_dir> <new_runs_dir>
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def setup_rows(runs: Path):
    native = json.loads((runs / "baseline" / "result.json").read_text())
    public = json.loads((runs / "reuse_image_0" / "result.json").read_text())
    out = {"native": {}, "public": {}, "windows": {}}
    for entry in native["setup"]:
        out["native"][entry["model"]] = (
            (entry["loaded_ns"] - entry["start_ns"]) / 1e9,
            (entry["pinned_ns"] - entry["loaded_ns"]) / 1e9)
    for entry in public["setup"]:
        out["public"][entry["model"]] = (
            (entry["registration_end_ns"] - entry["start_ns"]) / 1e9,
            (entry["end_ns"] - entry["registration_end_ns"]) / 1e9)
    out["windows"]["native"] = (native["setup_finished_ns"] - native["setup_start_ns"]) / 1e9
    out["windows"]["public"] = (public["setup_finished_ns"] - public["setup_start_ns"]) / 1e9
    return out


def main(argv):
    a, b = setup_rows(Path(argv[1]).resolve()), setup_rows(Path(argv[2]).resolve())
    models = list(a["public"])

    print(f"{'':>12} {'recorded reg':>13} {'new reg':>9} {'delta':>8} | "
          f"{'recorded ret':>13} {'new ret':>9} {'delta':>8}")
    for m in models:
        ar, at = a["public"][m]
        br, bt = b["public"][m]
        print(f"{m:>12} {ar:13.3f} {br:9.3f} {br-ar:+8.3f} | {at:13.3f} {bt:9.3f} {bt-at:+8.3f}")
    ar = sum(v[0] for v in a["public"].values()); at = sum(v[1] for v in a["public"].values())
    br = sum(v[0] for v in b["public"].values()); bt = sum(v[1] for v in b["public"].values())
    print(f"{'TOTAL':>12} {ar:13.3f} {br:9.3f} {br-ar:+8.3f} | {at:13.3f} {bt:9.3f} {bt-at:+8.3f}")

    print(f"\n{'':>12} {'recorded':>10} {'new':>10} {'delta':>9}")
    for role in ("native", "public"):
        x, y = a["windows"][role], b["windows"][role]
        print(f"{role+' setup':>12} {x:10.3f} {y:10.3f} {y-x:+9.3f}")
    ga = a["windows"]["public"] - a["windows"]["native"]
    gb = b["windows"]["public"] - b["windows"]["native"]
    print(f"{'gap':>12} {ga:10.3f} {gb:10.3f} {gb-ga:+9.3f}")
    print(f"{'gap %':>12} {100*(a['windows']['public']/a['windows']['native']-1):9.2f}% "
          f"{100*(b['windows']['public']/b['windows']['native']-1):9.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
