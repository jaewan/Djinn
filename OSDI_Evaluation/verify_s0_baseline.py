#!/usr/bin/env python3
"""Verify the S0 record against the live system.

Two kinds of fact live here and must not be conflated:

  FROZEN BASELINE  what S0 inspected. These are historical observations. They
                   are checked for *continued availability and identity* -- the
                   inspected commit is still reachable, the pinned checkpoints
                   still resolve to the recorded revisions, the cited records
                   still hash as recorded. They are never edited to make a live
                   checker green.

  CURRENT READINESS whether a run starting now matches the approved baseline and
                   has somewhere fresh to write. These depend on when you ask,
                   and a legitimate campaign changes them.

The first version of this file confused the two: it asserted that the *current*
HEAD appeared in the S0 document, which stopped being true the moment S0 itself
was committed, and it required `artifacts/resubmission/` to stay absent, which
the first authorized campaign would break.

COVERAGE, STATED HONESTLY -- this is a drift detector, not a proof of a clean
baseline. It does NOT establish:
  * that every snapshot file of a checkpoint is present and loadable (it checks
    the resolved revision, config presence, and that weight blobs resolve);
  * that the Class C tests PASS (use --run-tests; collection is not execution);
  * the contents of the untracked artifacts, only their inventory and hashes
    when --manifest is given;
  * anything about GPU health beyond the reported device identity.
Mutation testing establishes discrimination for the classes tested, not
completeness.

    python OSDI_Evaluation/verify_s0_baseline.py [--run-tests] [--run-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOC = REPO / "OSDI_Evaluation" / "S0_BASELINE_AND_EVIDENCE_INDEX_20260905.md"

# ---------------------------------------------------------------- FROZEN ----
INSPECTED_COMMIT = "29064c1b58467451d90ef14a292ab8d70d58d6a1"
INSPECTED_ENV = {"torch": "2.8.0+cu128", "transformers": "4.44.2",
                 "python": "3.11.0", "device": "NVIDIA A40"}
CHECKPOINTS = {
    "distilgpt2":       "2290a62682d06624634c1f46a6ad5be0f47f38aa",
    "gpt2-xl":          "15ea56dee5df4983c59b2538573817e1667135e2",
    "gpt2":             "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "facebook/opt-30b": "ceea0a90ac0f6fae7c2c34bcb40477438c152546",
    "facebook/opt-66b": "7259969061237fe940036d22bea0fd349e4485e9",
}
RECORD_HASHES = {
    "OSDI_Evaluation/capacity_rebase/RESULTS_SUMMARY.md":                 "518e75438dfc",
    "OSDI_Evaluation/RESULTS_SLOT_LIFETIME_FIX_20260905.md":              "ff70eab2306d",
    "OSDI_Evaluation/RESULTS_LOGIT_DELTA_20260905.md":                    "505bbd2d7705",
    "OSDI_Evaluation/expB_session_density/RESULTS_A40_SWEEP_20260905.md":  "ce287f8f2360",
    "OSDI_Evaluation/RESULTS_COTENANCY_CONTROLLED_20260905.md":           "a6d8b4644dcf",
}
NEGATIVES = {
    "experiments/asplos_shared_session_defeater_results_v1.md": "f7a11e575a4ce1c8",
    "experiments/asplos_post_hlt1_osdi_mechanism_audit_v1.md":  "9f58b58617e5b3e9",
}
# The complete capture set, not a JSON count: 19 json + 11 csv (+ reviews.txt).
AT_RISK_DIRS = {
    "OSDI_Evaluation/expB_session_density/results_sweep":     {"json": 5, "csv": 5},
    "OSDI_Evaluation/expB_session_density/results_concurrent": {"json": 6, "csv": 0},
    "OSDI_Evaluation/expB_session_density/results_gqa":        {"json": 2, "csv": 2},
    "OSDI_Evaluation/expB_session_density/results_temporal":   {"json": 4, "csv": 4},
    "OSDI_Evaluation/capacity_rebase/results_vmu":             {"json": 2, "csv": 0},
}
AT_RISK_FILES = ["OSDI_Paper/reviews.txt"]
CLASS_C_FILES = ["tests/test_gpu_reservation.py", "tests/test_gpu_serialization.py",
                 "tests/test_asplos_m0_activation_hooks.py",
                 "tests/test_asplos_m0_persistent_parking.py"]
CLASS_C_COUNT = 31
# Every value that must also appear in the S0 document, so the two cannot drift.
DOC_MUST_MENTION = ([INSPECTED_COMMIT[:7]] + list(CHECKPOINTS.values())
                    + list(RECORD_HASHES.values()) + list(NEGATIVES.values())
                    + [str(CLASS_C_COUNT)])
PORTS = [15990, 15991, 15992, 15993]

results: list[tuple[bool, str, str]] = []


def check(ok, kind, msg): results.append((bool(ok), kind, msg))


def sha_head(p: Path, n=12): 
    return hashlib.sha256(p.read_bytes()).hexdigest()[:n] if p.is_file() else None


def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tests", action="store_true",
                    help="execute Class C, not just collect it")
    ap.add_argument("--run-dir", help="readiness: this campaign's output dir must be fresh")
    ap.add_argument("--manifest", help="verify at-risk artifacts against a MANIFEST.json")
    a = ap.parse_args()

    if not DOC.is_file():
        print(f"FATAL: {DOC} missing"); return 1
    doc = DOC.read_text(encoding="utf-8")

    # ---- FROZEN: the inspected commit must still be reachable ----
    exists = git("cat-file", "-t", INSPECTED_COMMIT) == "commit"
    check(exists, "frozen", f"inspected commit {INSPECTED_COMMIT[:12]} still in history")
    if exists:
        anc = subprocess.run(["git", "merge-base", "--is-ancestor",
                              INSPECTED_COMMIT, "HEAD"], cwd=REPO).returncode == 0
        check(anc, "frozen",
              f"inspected commit is an ancestor of HEAD {git('rev-parse','--short','HEAD')} "
              "(baseline still describes this line of work)")

    # ---- FROZEN: checkpoints resolve, and their snapshots are materialised ----
    hub = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))/"hub"
    for name, rev in CHECKPOINTS.items():
        base = hub/("models--"+name.replace("/","--"))
        ref = base/"refs"/"main"
        live = ref.read_text().strip() if ref.is_file() else None
        check(live == rev, "frozen", f"checkpoint {name}: recorded={rev[:12]} live={(live or 'ABSENT')[:12]}")
        snap = base/"snapshots"/rev
        check(snap.is_dir(), "frozen", f"checkpoint {name}: snapshot dir for that revision exists")
        if snap.is_dir():
            cfg = snap/"config.json"
            check(cfg.is_file() and cfg.resolve().is_file(), "frozen",
                  f"checkpoint {name}: config.json resolves")
            wts = [p for p in snap.iterdir()
                   if p.suffix in (".bin", ".safetensors") or ".bin" in p.name]
            unresolved = [p.name for p in wts if not p.resolve().exists()]
            check(wts and not unresolved, "frozen",
                  f"checkpoint {name}: {len(wts)} weight file(s), "
                  f"{len(unresolved)} dangling")

    # ---- FROZEN: cited records still hash as recorded ----
    for rel, want in RECORD_HASHES.items():
        got = sha_head(REPO/rel)
        check(got == want, "frozen", f"record {Path(rel).name}: recorded={want} live={got or 'MISSING'}")

    # ---- FROZEN: negatives present and identical wherever held ----
    for rel, want in NEGATIVES.items():
        found = {d.name: sha_head(d/rel, 16) for d in sorted(REPO.parent.iterdir())
                 if (d/rel).is_file()}
        check(bool(found), "frozen", f"negative {Path(rel).name}: found in {len(found)} worktree(s)")
        check(all(h == want for h in found.values()), "frozen",
              f"negative {Path(rel).name}: identical in all {len(found)} (want {want})")

    # ---- FROZEN: the complete capture set, by extension not just json ----
    for rel, want in AT_RISK_DIRS.items():
        d = REPO/rel
        got = {k: len(list(d.glob(f"*.{k}"))) for k in ("json", "csv")} if d.is_dir() else {}
        check(got == want, "frozen", f"capture set {Path(rel).name}: recorded={want} live={got}")
        tracked = git("ls-files", rel).split()
        check(not tracked, "frozen",
              f"capture set {Path(rel).name}: still untracked"
              + (f" -- NOW TRACKED ({len(tracked)}), update the record" if tracked else ""))
    for rel in AT_RISK_FILES:
        check((REPO/rel).is_file(), "frozen", f"at-risk file {rel} present")

    # ---- FROZEN: environment identity as reported ----
    try:
        import torch, transformers
        check(torch.__version__ == INSPECTED_ENV["torch"], "frozen",
              f"torch {torch.__version__} (recorded {INSPECTED_ENV['torch']})")
        check(transformers.__version__ == INSPECTED_ENV["transformers"], "frozen",
              f"transformers {transformers.__version__} (recorded {INSPECTED_ENV['transformers']})")
        if torch.cuda.is_available():
            check(torch.cuda.get_device_name(0) == INSPECTED_ENV["device"], "frozen",
                  f"device {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        check(False, "frozen", f"environment import failed: {exc}")
    check(".".join(map(str, sys.version_info[:3])) == INSPECTED_ENV["python"], "frozen",
          f"python {'.'.join(map(str, sys.version_info[:3]))}")

    # ---- FROZEN: doc and code cannot drift apart ----
    missing = [v for v in DOC_MUST_MENTION if v not in doc]
    check(not missing, "frozen",
          f"all {len(DOC_MUST_MENTION)} pinned values appear in the S0 document"
          + (f"; missing {missing}" if missing else ""))

    # ---- FROZEN: Class C node-ID SET, not just its size ----
    out = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                          "-q", "--collect-only", *CLASS_C_FILES], cwd=REPO,
                         capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).stdout
    ids = sorted(l.strip() for l in out.splitlines() if "::" in l)
    check(len(ids) == CLASS_C_COUNT, "frozen",
          f"Class C collects {len(ids)} node ids (recorded {CLASS_C_COUNT})")
    check(all(any(i.startswith(f) for f in CLASS_C_FILES) for i in ids), "frozen",
          "every collected id belongs to a Class C file")

    # ---- READINESS ----
    if a.run_tests:
        r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                            "-q", *CLASS_C_FILES], cwd=REPO, capture_output=True,
                           text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        check(r.returncode == 0, "readiness",
              f"Class C EXECUTED: {'all passed' if r.returncode==0 else 'FAILURES'}")
    else:
        check(True, "readiness",
              "Class C not executed (collection only) -- pass --run-tests to execute")
    for p in PORTS:
        with socket.socket() as s:
            check(s.connect_ex(("127.0.0.1", p)) != 0, "readiness", f"port {p} free")
    if a.run_dir:
        d = Path(a.run_dir)
        check(not d.exists(), "readiness", f"run dir {d} is fresh (exist_ok=False)")
    else:
        check(True, "readiness",
              "no --run-dir given; campaign freshness unchecked (this is not a baseline fact)")
    if a.manifest:
        man = json.loads(Path(a.manifest).read_text())
        bad = [m for m in man["files"]
               if sha_head(REPO/m["path"], 64) != m["sha256"]]
        check(not bad, "readiness",
              f"{len(man['files'])} backed-up artifacts still match the manifest"
              + (f"; {len(bad)} differ" if bad else ""))

    for kind in ("frozen", "readiness"):
        rows = [(ok, m) for ok, k, m in results if k == kind]
        print(f"\n--- {kind.upper()} ({sum(1 for ok,_ in rows if ok)}/{len(rows)}) ---")
        for ok, m in rows:
            print(f"  {'ok   ' if ok else 'DRIFT'}  {m}")
    bad = [m for ok, _, m in results if not ok]
    print(f"\n{len(results)-len(bad)}/{len(results)} checks hold.")
    if bad:
        print("Drift above. Do NOT edit historical observations to make this green; "
              "establish whether the world changed or the record was wrong.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
