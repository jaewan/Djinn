"""Regenerate the measured blocks of docs/TARGET_SCENARIO_IDLE_TENANCY_20260914.md.

  usage: render.py [tenancy.jsonl] [target.md]

Sources: tenancy.jsonl (a401, read-only) and the two floor constants measured by
ctx_floor.py on an idle A40. Writes only between the <!--MARKER--> anchors.
"""
import datetime, json, re, sys, collections
from pathlib import Path

HERE  = Path(__file__).resolve().parent
TRACE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tenancy.jsonl"
DOC   = Path(sys.argv[2]) if len(sys.argv) > 2 else (
        HERE.parents[2] / "docs" / "TARGET_SCENARIO_IDLE_TENANCY_20260914.md")
CTX, EAGER = 262, 1112     # measured on an idle A40: bare context (lazy modules);
                           # context + all kernel images + cuBLAS handle (eager).
                           # EAGER is the asymptote a long-lived lazy-loading
                           # process converges to as it faults modules in.
# Per-restore costs and sustainable N from RESULTS_GQA_AND_CONCURRENCY_20260905.md.
# That document's own errata (its line 3) labels the sustainable-density table a
# CONDITIONAL MODEL, not measured serving capacity, and these session geometries
# are not these tenants' -- nothing here measures restoring a Jupyter kernel.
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
def _stamp(value):
    return datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")


# Span comes from the recorded timestamps. Multiplying the sample count by the
# nominal period assumed exactly 60 s between rows; deduplicating an overlap
# from two concurrently running samplers leaves sub-period gaps, and the
# reported window came out longer than the trace actually covered.
first_stamp, last_stamp = _stamp(rows[0]["time"]), _stamp(rows[-1]["time"])
span = last_stamp - first_stamp
span_text = f"{int(span.total_seconds()) // 60} min {int(span.total_seconds()) % 60} s"
gaps = [( _stamp(b["time"]) - _stamp(a["time"]) ).total_seconds() for a, b in zip(rows, rows[1:])]
max_gap = max(gaps) if gaps else 0.0
G = lambda mib: mib / 1024.0
pct = lambda mib: 100.0 * mib / CARD

blocks = {}

utils = sorted({r["gpu_util_pct"] for r in rows if "gpu_util_pct" in r})
util_text = (f"{utils[0]} % in every one of {len(rows)} samples" if len(utils) == 1
             else f"min {utils[0]} %, max {utils[-1]} %, distinct {utils}")

blocks["NUMBERS"] = f"""| | |
|---|---:|
| compute processes ("tenants") | **{N}** |
| GPU memory they hold | **{HELD:,} MiB = {G(HELD):.1f} GiB = {pct(HELD):.1f} % of the card** |
| GPU utilisation across the window | **{util_text}** |
| longest gap between samples | {max_gap:.0f} s |
| samples / observation window | {len(rows)} / {span_text} |
| per-PID footprint drift across the window | **{drift} of {N} processes** |
| process age (elapsed), min / median / max | {ages[0]:.1f} d / {med:.1f} d / {ages[-1]:.1f} d |
| host CPU %, max over all tenants | {max(p.get('cpu_pct', 0) for p in last):.1f} % |
| per-tenant held MiB | {', '.join(f'{s:,}' for s in sizes)} |
| distinct owners | {', '.join(sorted({p.get('user','?') for p in last}))} |"""

blocks["DECOMP"] = f"""| layer | GiB | % of card | % of everything held | status |
|---|---:|---:|---:|---|
| total held by the {N} tenants | **{G(HELD):.1f}** | {pct(HELD):.1f} % | 100 % | measured |
| CUDA context, at the measured lazy floor ({N} x {CTX} MiB) | **{G(N*CTX):.1f}** | {pct(N*CTX):.1f} % | {100*N*CTX/HELD:.1f} % | **lower bound, proved** |
| context + kernel images, at the measured asymptote ({N} x {EAGER} MiB) | {G(N*EAGER):.1f} | {pct(N*EAGER):.1f} % | {100*N*EAGER/HELD:.1f} % | hypothesis |
| the leanest tenant's whole footprint ({N} x {FLOOR:,} MiB) | {G(N*FLOOR):.1f} | {pct(N*FLOOR):.1f} % | {100*N*FLOOR/HELD:.1f} % | upper bound on the tax, not a decomposition |
| above the leanest tenant's footprint | {G(HELD-N*FLOOR):.1f} | {pct(HELD-N*FLOOR):.1f} % | {100*(HELD-N*FLOOR)/HELD:.1f} % | unidentified |

**Only the second row is established.** Every CUDA process pays at least {CTX} MiB
here -- measured on an identical A40, and a floor that can only grow -- so
{G(N*CTX):.1f} GiB ({pct(N*CTX):.1f} % of the card) is per-process tax independent of what
the tenants run. The rows below it are not decompositions: a {FLOOR:,} MiB footprint
and a {EAGER} MiB probe reaching a similar total does not establish that the
tenant's total is composed the same way, and lazy loading guarantees no
convergence to this probe's particular set of kernel images -- a process may
never touch them, or may load libraries the probe does not."""

lines = ["| geometry | assumed return interval | restore capacity | restore demand | utilisation |",
         "|---|---|---:|---:|---:|",
         "| | *(the a401 rows are conditional: the trace establishes 0 % utilisation "
         "across its window, NOT that these tenants go days between GPU work)* | | | |"]
for geom, ms, n_pub in RESTORE:
    cap = 1000.0 / ms
    for label, n, T, af in [(f"IF the 18 returned every {ages[0]:.1f} d (shortest process age)", N, ages[0]*86400, 0.0),
                            (f"IF the 18 returned every {med:.1f} d (median process age)", N, med*86400, 0.0),
                            (f"agent, 2 s tool call, af = 0.2, N = {n_pub}", n_pub, 2.0, 0.2)]:
        d = n * (1 - af) / T
        u = 100 * d / cap
        lines.append(f"| {geom} | {label} | {cap:.1f}/s | {d:.3g}/s | "
                     f"**{u:.4g} %**{' — at the published bound' if u > 99 else ''} |")
for geom, ms, _ in RESTORE:
    lines.append(f"| {geom} | all {N} return at once, at this geometry's measured per-restore cost | — | — | "
                 f"**{N*ms:.0f} ms** total |")
blocks["REGIME"] = "\n".join(lines)

blocks["RECLAIM"] = f"""| collapsing {N} contexts to 1, priced at | reclaimed | % of card | status |
|---|---:|---:|---|
| the measured lazy floor ({CTX} MiB) | **{G((N-1)*CTX):.1f} GiB** | **{pct((N-1)*CTX):.1f} %** | **established** |
| the measured asymptote ({EAGER} MiB) | {G((N-1)*EAGER):.1f} GiB | {pct((N-1)*EAGER):.1f} % | hypothesis |
| the leanest tenant's footprint ({FLOOR:,} MiB) | {G((N-1)*FLOOR):.1f} GiB | {pct((N-1)*FLOOR):.1f} % | upper bound |

The first row is what this measurement supports. The others require knowing how
the tenants' footprints are composed, which nothing here establishes.

**And this term is not distinctive to Djinn.** Any shared model server -- Triton,
vLLM, a plain multi-client process -- also collapses N contexts to one. Context
amortisation is table stakes; what would distinguish a lifetime-decoupled runtime
is private state surviving non-residency, which is a different claim needing
different evidence."""

text = DOC.read_text()
for key, body in blocks.items():
    marker = f"<!--{key}-->"
    pattern = re.compile(re.escape(marker) + r"(?:.*?<!--/" + key + r"-->)?", re.S)
    text = pattern.sub(marker + "\n" + body + "\n<!--/" + key + "-->", text, count=1)
DOC.write_text(text)
print(f"rendered {len(blocks)} blocks from {len(rows)} samples ({span_text} window), "
      f"{N} tenants, {HELD:,} MiB held, drift {drift}, utilisation {util_text}")
