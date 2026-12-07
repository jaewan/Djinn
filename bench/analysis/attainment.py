"""Analysis (SPEC 'Metrics'): attainment and goodput from result logs of any runner.

Usage: python -m analysis.attainment LOG [LOG ...] [--json summary.json] [--table table.txt]
                                     [--reference-system SYS] [--s 1.5 2 3 5] [--targets 0.9 0.95 0.99]
Isolated references: result logs whose trace header has 'isolated': '<class>' (N = 1, one tenant); per
(system, class) the median first-output time, time per output token and tensor step time over ok units after
warm-up. By default each system is judged against its own references (SPEC); --reference-system judges
every system against one system's references.
"""
import argparse
import json
import math
import statistics
from collections import defaultdict

S_LIST = (1.5, 2.0, 3.0, 5.0)
TARGETS = (0.90, 0.95, 0.99)
FAIL = ("refused", "error", "oom")
COMPONENTS = ("first", "per_token", "tensor", "refused", "error", "oom", "unfinished")


def load_run(path):
    rows = [json.loads(x) for x in open(path) if x.strip()]
    head = next(r for r in rows if r["kind"] == "run")
    end = next((r for r in rows if r["kind"] == "run_end"), None)
    units = [r for r in rows if r["kind"] in ("turn", "step")]
    th = head["trace_header"]
    if end is not None:
        stop = end["stop"]
    else:  # crashed run: last observed timestamp
        stop = max([head["start"]] + [t for u in units for t in (u["ready"], u.get("first"), u.get("end"))
                                      if t is not None])
    return {"path": str(path), "system": head["system"], "lineage": th["lineage"], "n": th["n_tenants"],
            "seed": th["seed"], "isolated": th.get("isolated"), "warmup_s": th["warmup_s"], "start": head["start"],
            "stop": stop, "complete": end is not None, "tenants": head["tenants"], "units": units,
            "memory": {k: v for k, v in (end or {}).items() if k.endswith("_bytes")}}


def measured(run):
    """(class, metric, value) of ok units after warm-up."""
    for u in run["units"]:
        if u["status"] != "ok" or u["ready"] - run["start"] < run["warmup_s"]:
            continue
        cls = run["tenants"][u["tenant"]]
        if u["kind"] == "turn":
            yield cls, "first", u["first"] - u["ready"]
            if u["tokens_out"] > 1:
                yield cls, "per_token", (u["end"] - u["first"]) / (u["tokens_out"] - 1)
        else:
            yield cls, "tensor", u["end"] - u["ready"]


def references(runs):
    vals = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["isolated"]:
            for cls, metric, v in measured(r):
                vals[(r["system"], cls)][metric].append(v)
    return {k: {m: statistics.median(v) for m, v in d.items()} | {"samples": sum(len(v) for v in d.values())}
            for k, d in vals.items()}


def judge(u, ref, s, stop):
    """-> 'ok', a miss component, or 'excluded' (unfinished and not yet past its SLO)."""
    st = u["status"]
    if st in FAIL:
        return st
    if u["kind"] == "step":
        if st == "unfinished":
            return "unfinished" if stop - u["ready"] > s * ref["tensor"] else "excluded"
        return "ok" if u["end"] - u["ready"] <= s * ref["tensor"] else "tensor"
    ttft, tpot = s * ref["first"], s * ref.get("per_token", math.inf)
    if st == "unfinished":
        f = u.get("first")
        if f is None:
            return "unfinished" if stop - u["ready"] > ttft else "excluded"
        if f - u["ready"] > ttft:
            return "unfinished"
        target = u.get("tokens_target")
        if target:  # even if the remaining tokens took no time, the average is already too slow
            late = target > 1 and stop - f > tpot * (target - 1)
        else:  # m2_sched2 rule without the target length
            late = u["tokens_out"] > 1 and (stop - f) / (u["tokens_out"] - 1) > tpot
        return "unfinished" if late else "excluded"
    if u["first"] - u["ready"] > ttft:
        return "first"
    if u["tokens_out"] > 1 and (u["end"] - u["first"]) / (u["tokens_out"] - 1) > tpot:
        return "per_token"
    return "ok"


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def points(runs, refs, s_list=S_LIST, reference_system=None):
    groups, missing = defaultdict(list), set()
    for r in runs:
        if not r["isolated"]:
            groups[(r["system"], r["lineage"], r["n"])].append(r)
    out = []
    for (system, lineage, n), rs in sorted(groups.items()):
        ref_sys = reference_system or system
        need = {(ref_sys, r["tenants"][u["tenant"]]) for r in rs for u in r["units"]}
        lack = sorted(k for k in need if k not in refs)
        if lack:
            missing.update(lack)
            continue
        for s in s_list:
            ok = total = excluded = warm = 0
            miss = dict.fromkeys(COMPONENTS, 0)
            for r in rs:
                for u in r["units"]:
                    if u["ready"] - r["start"] < r["warmup_s"]:
                        warm += 1
                        continue
                    v = judge(u, refs[(ref_sys, r["tenants"][u["tenant"]])], s, r["stop"])
                    if v == "excluded":
                        excluded += 1
                        continue
                    total += 1
                    if v == "ok":
                        ok += 1
                    else:
                        miss[v] += 1
            lo, hi = wilson(ok, total)
            mem = defaultdict(int)
            for r in rs:
                for k, v in r["memory"].items():
                    mem[k] = max(mem[k], v)
            out.append({"system": system, "lineage": lineage, "n": n, "s": s, "seeds": sorted(r["seed"] for r in rs),
                        "ok": ok, "samples": total, "attainment": ok / total if total else None,
                        "wilson_lo": lo, "wilson_hi": hi, "misses": miss, "unfinished_excluded": excluded,
                        "warmup_excluded": warm, "incomplete_runs": sum(not r["complete"] for r in rs),
                        "reference_system": ref_sys, "memory_max": dict(mem)})
    return out, sorted(missing)


def goodput(curve, target, key="attainment"):
    """curve: [(n, value)]. -> (monotone, interpolated, censored).

    monotone: largest tested N with every tested N' <= N at or above target (0 if the smallest fails);
    interpolated: linear between the last passing and the first failing point of that prefix (None if the
    smallest tested N fails); censored: every tested N passed (goodput >= the largest N)."""
    curve = sorted(curve)
    mono, prev = 0, None
    for n, a in curve:
        if a is None or a < target:
            if prev is None:
                return 0, None, False
            n0, a0 = prev
            a = 0.0 if a is None else a
            return mono, n0 + (a0 - target) / (a0 - a) * (n - n0), False
        mono, prev = n, (n, a)
    return mono, (float(mono) if curve else None), bool(curve)


def goodputs(pts, targets=TARGETS):
    curves = defaultdict(list)
    for p in pts:
        curves[(p["system"], p["lineage"], p["s"])].append(p)
    out = []
    for (system, lineage, s), ps in sorted(curves.items()):
        for t in targets:
            m, i, c = goodput([(p["n"], p["attainment"]) for p in ps], t)
            mw, iw, _ = goodput([(p["n"], p["wilson_lo"]) for p in ps], t)
            out.append({"system": system, "lineage": lineage, "s": s, "target": t, "goodput": m,
                        "goodput_interp": i, "censored": c, "goodput_wilson_lo": mw,
                        "goodput_wilson_lo_interp": iw, "n_tested": sorted(p["n"] for p in ps)})
    return out


def table(summary):
    f = lambda v, d=3: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["ATTAINMENT", f"{'system':<14}{'lin':<4}{'N':>4}{'s':>5}{'att':>7}{'wilson95':>16}{'samples':>8}"
             f"{'first':>6}{'tok':>5}{'tens':>5}{'fail':>5}{'unf':>5}{'unf_x':>6}"]
    for p in summary["points"]:
        m = p["misses"]
        lines.append(f"{p['system']:<14}{p['lineage']:<4}{p['n']:>4}{p['s']:>5}{f(p['attainment']):>7}"
                     f"{'[' + f(p['wilson_lo']) + ',' + f(p['wilson_hi']) + ']':>16}{p['samples']:>8}"
                     f"{m['first']:>6}{m['per_token']:>5}{m['tensor']:>5}"
                     f"{m['refused'] + m['error'] + m['oom']:>5}{m['unfinished']:>5}{p['unfinished_excluded']:>6}")
    lines += ["", "GOODPUT (largest N with all N' <= N at target; interp; on Wilson lower bound)",
              f"{'system':<14}{'lin':<4}{'s':>5}{'target':>7}{'N':>4}{'interp':>8}{'N_wlo':>6}{'interp_wlo':>11}"]
    for g in summary["goodput"]:
        cen = ">=" if g["censored"] else ""
        lines.append(f"{g['system']:<14}{g['lineage']:<4}{g['s']:>5}{g['target']:>7}{cen + str(g['goodput']):>4}"
                     f"{f(g['goodput_interp'], 2):>8}{g['goodput_wilson_lo']:>6}{f(g['goodput_wilson_lo_interp'], 2):>11}")
    if summary["missing_references"]:
        lines += ["", "MISSING REFERENCES (groups skipped): " + ", ".join(map(str, summary["missing_references"]))]
    return "\n".join(lines)


def analyse(paths, reference_system=None, s_list=S_LIST, targets=TARGETS):
    runs = [load_run(p) for p in paths]
    refs = references(runs)
    pts, missing = points(runs, refs, s_list, reference_system)
    return {"references": [{"system": k[0], "class": k[1], **v} for k, v in sorted(refs.items())],
            "points": pts, "goodput": goodputs(pts, targets), "missing_references": [list(m) for m in missing],
            "runs": [{k: r[k] for k in ("path", "system", "lineage", "n", "seed", "isolated", "complete")}
                     for r in runs]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--table")
    ap.add_argument("--reference-system")
    ap.add_argument("--s", type=float, nargs="+", default=list(S_LIST))
    ap.add_argument("--targets", type=float, nargs="+", default=list(TARGETS))
    a = ap.parse_args(argv)
    summary = analyse(a.logs, a.reference_system, a.s, a.targets)
    text = table(summary)
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=1)
    if a.table:
        open(a.table, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
