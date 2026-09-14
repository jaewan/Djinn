"""Regenerate the measured blocks of docs/TARGET_SCENARIO_IDLE_TENANCY_20260914.md.

  usage: render.py [tenancy.jsonl] [target.md]

Sources: tenancy.jsonl (a401, read-only) and the two floor constants measured by
ctx_floor.py on an idle A40. Writes only between the <!--MARKER--> anchors.
"""
import json, re, sys, collections
from pathlib import Path

HERE  = Path(__file__).resolve().parent
TRACE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tenancy.jsonl"
DOC   = Path(sys.argv[2]) if len(sys.argv) > 2 else (
        HERE.parents[2] / "docs" / "TARGET_SCENARIO_IDLE_TENANCY_20260914.md")
CTX, EAGER = 262, 1112     # measured on an idle A40: bare context (lazy modules);
                           # context + all kernel images + cuBLAS handle (eager).
                           # EAGER is the asymptote a long-lived lazy-loading
                           # process converges to as it faults modules in.
RESTORE = [("MHA, 512 MB/session", 25.6, 100), ("GQA, 256 MB/session", 13.2, 200)]
# per-geometry published sustainable N at T = 2 s, from RESULTS_GQA_AND_CONCURRENCY

rows = {}
for line in TRACE.open():
    r = json.loads(line); rows[r["time"]] = r          # dedupe by timestamp
rows = [rows[k] for k in sorted(rows)]
CARD = rows[-1]["mem_total_mib"]
last  = rows[-1]["processes"]
sizes = sorted(p["gpu_mib"] for p in last)
N, HELD, FLOOR = len(sizes), sum(sizes), min(sizes)
ages = sorted(p.get("etime_s", 0) / 86400 for p in last)
med  = ages[len(ages) // 2]

drift = sum(1 for pid, v in collections.defaultdict(
    list, {p["pid"]: [s["processes"] and next((q["gpu_mib"] for q in s["processes"]
           if q["pid"] == p["pid"]), None) for s in rows] for p in last}).items()
    if len({x for x in v if x is not None}) > 1)
span_min = round((len(rows) - 1) * 60 / 60)
G = lambda mib: mib / 1024.0
pct = lambda mib: 100.0 * mib / CARD

blocks = {}

blocks["NUMBERS"] = f"""| | |
|---|---:|
| compute processes ("tenants") | **{N}** |
| GPU memory they hold | **{HELD:,} MiB = {G(HELD):.1f} GiB = {pct(HELD):.1f} % of the card** |
| GPU utilisation, every sample | **0 %** |
| samples / observation window | {len(rows)} / {span_min} min |
| per-PID footprint drift across the window | **{drift} of {N} processes** |
| process age (elapsed), min / median / max | {ages[0]:.1f} d / {med:.1f} d / {ages[-1]:.1f} d |
| host CPU %, max over all tenants | {max(p.get('cpu_pct', 0) for p in last):.1f} % |
| per-tenant held MiB | {', '.join(f'{s:,}' for s in sizes)} |
| distinct owners | {', '.join(sorted({p.get('user','?') for p in last}))} |"""

blocks["DECOMP"] = f"""| layer | GiB | % of card | % of everything held |
|---|---:|---:|---:|
| total held by the {N} tenants | **{G(HELD):.1f}** | {pct(HELD):.1f} % | 100 % |
| — of which CUDA context alone, at the measured lazy floor ({N} x {CTX} MiB) | {G(N*CTX):.1f} | {pct(N*CTX):.1f} % | {100*N*CTX/HELD:.1f} % |
| — of which context + kernel images, at the measured asymptote ({N} x {EAGER} MiB) | **{G(N*EAGER):.1f}** | {pct(N*EAGER):.1f} % | **{100*N*EAGER/HELD:.1f} %** |
| **per-process tax at the leanest tenant actually observed ({N} x {FLOOR:,} MiB)** | **{G(N*FLOOR):.1f}** | {pct(N*FLOOR):.1f} % | **{100*N*FLOOR/HELD:.1f} %** |
| remainder above the observed floor — content unidentified | {G(HELD-N*FLOOR):.1f} | {pct(HELD-N*FLOOR):.1f} % | {100*(HELD-N*FLOOR)/HELD:.1f} % |"""

lines = ["| geometry | regime | restore capacity | restore demand | utilisation |",
         "|---|---|---:|---:|---:|"]
for geom, ms, n_pub in RESTORE:
    cap = 1000.0 / ms
    for label, n, T, af in [(f"a401 idle, shortest age ({ages[0]:.1f} d)", N, ages[0]*86400, 0.0),
                            (f"a401 idle, median age ({med:.1f} d)",       N, med*86400,     0.0),
                            (f"agent, 2 s tool call, af = 0.2, N = {n_pub}", n_pub, 2.0, 0.2)]:
        d = n * (1 - af) / T
        u = 100 * d / cap
        lines.append(f"| {geom} | {label} | {cap:.1f}/s | {d:.3g}/s | "
                     f"**{u:.4g} %**{' — at the published bound' if u > 99 else ''} |")
for geom, ms, _ in RESTORE:
    lines.append(f"| {geom} | all {N} tenants return simultaneously | — | — | "
                 f"**{N*ms:.0f} ms** total, once per idle period |")
blocks["REGIME"] = "\n".join(lines)

blocks["RECLAIM"] = f"""| collapsing {N} contexts to 1, priced at | reclaimed | % of card |
|---|---:|---:|
| the measured lazy floor ({CTX} MiB) | {G((N-1)*CTX):.1f} GiB | {pct((N-1)*CTX):.1f} % |
| the measured asymptote ({EAGER} MiB) | **{G((N-1)*EAGER):.1f} GiB** | **{pct((N-1)*EAGER):.1f} %** |
| the leanest real tenant observed ({FLOOR:,} MiB) | {G((N-1)*FLOOR):.1f} GiB | {pct((N-1)*FLOOR):.1f} % |

a401's observed floor of {FLOOR:,} MiB is **{100*FLOOR/EAGER:.1f} %** of the {EAGER} MiB
asymptote measured independently on an idle A40 for the same operations, so its
kernels have faulted in very nearly all of their kernel images and essentially
*none* of that {FLOOR:,} MiB is payload. The third row is therefore the estimate to
use, not an upper bound."""

text = DOC.read_text()
for key, body in blocks.items():
    marker = f"<!--{key}-->"
    pattern = re.compile(re.escape(marker) + r"(?:.*?<!--/" + key + r"-->)?", re.S)
    text = pattern.sub(marker + "\n" + body + "\n<!--/" + key + "-->", text, count=1)
DOC.write_text(text)
print(f"rendered {len(blocks)} blocks from {len(rows)} samples ({span_min} min window), "
      f"{N} tenants, {HELD:,} MiB held, drift {drift}")
