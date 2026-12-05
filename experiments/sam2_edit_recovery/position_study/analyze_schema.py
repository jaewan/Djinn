"""Verify the A40 schema-comparison receipts and report per-process measurements."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from analyze import correction_transfers, EXP, LABELS, MIB
from schema_compare import schedule
from reproduce import sha


def summarize(root):
    campaign = root / "campaign"
    manifest = json.loads((campaign / "manifest.json").read_text())
    assert manifest["runner_sha256"] == sha(Path(__file__).with_name("schema_compare.py"))
    assert manifest["measure_sha256"] == sha(Path(__file__).with_name("measure.py"))
    assert manifest["schedule"] == [list(row) for row in schedule()]
    qualified_source = json.loads((root / "qualification/source.json").read_text())
    rows = []
    for placement, block, policy, cap in schedule():
        path = campaign / f"{placement}-{cap or 'roomy'}-{policy}-{block}.json.gz"
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        assert data["source"] == qualified_source, f"source mismatch in {path}"
        assert (data["placement"], data["block"], data["policy"], data["cap_mib"]) == (placement, block, policy, cap)
        assert data["oracle_sha256"] == sha(EXP / "results" / ("qualified_" + placement) / "oracle.json")
        assert len(data["episodes"]) == (1 if cap else 3)
        start_peak = data["startup_gpu"]["allocated_bytes.all.peak"]
        start_reserved = data["startup_gpu"]["reserved_bytes.all.peak"]
        assert 0 < start_peak <= start_reserved
        if cap:
            assert start_reserved <= cap * MIB
        for idx, episode in enumerate(data["episodes"]):
            offers = episode["offers"]
            assert [row["label"] for row in offers] == LABELS
            assert episode["joint"] == all(r["status"] == "ok" for r in offers)
            assert cap or episode["joint"]
            issued = [r for r in offers if r["status"] != "missing_predecessor"]
            for r in issued:
                assert r["ms"] > 0 and 0 < r["peak_allocated_bytes"] <= r["peak_reserved_bytes"]
                if cap:
                    assert r["peak_reserved_bytes"] <= cap * MIB
                if r["status"] != "ok":
                    assert cap and r["allocator_ooms"] > 0 and "out of memory" in str(r["error"]).lower()
            rows.append(dict(placement=placement, cap_mib=cap, policy=policy, block=block,
                             episode=idx, completed=episode["joint"], elapsed_ms=episode["whole_ms"],
                             alice_completed=all(r["status"] == "ok" for r in offers if r["user"] == "alice"),
                             bob_completed=all(r["status"] == "ok" for r in offers if r["user"] == "bob"),
                             ready_ms=data["startup_ms"], startup_peak_mib=start_peak/MIB,
                             peak_mib=max(r["peak_allocated_bytes"] for r in issued)/MIB,
                             correction_ms=next((r["ms"] for r in offers if r["label"] == "alice_correction"
                                                 and r["status"] == "ok"), None),
                             refusals=[r["label"] for r in issued if r["status"] != "ok"],
                             missing=[r["label"] for r in offers if r["status"] == "missing_predecessor"]))
    groups = defaultdict(list)
    for row in rows:
        groups[row["placement"], row["policy"], row["cap_mib"]].append(row)
    aggregates = []
    for (placement, policy, cap), group in groups.items():
        cold = [r for r in group if r["episode"] == 0]
        warm = [r for r in group if r["episode"] > 0]
        completed = [r for r in cold if r["completed"]]
        aggregates.append(dict(placement=placement, policy=policy, cap_mib=cap,
                               cold_completed=len(completed), cold_offered=len(cold),
                               cold_ready_ms=median(r["ready_ms"] for r in cold),
                               cold_complete_ms=median(r["elapsed_ms"] for r in completed) if completed else None,
                               warm_complete_ms=median(r["elapsed_ms"] for r in warm) if warm else None,
                               warm_correction_ms=median(r["correction_ms"] for r in warm) if warm else None,
                               startup_peak_mib=max(r["startup_peak_mib"] for r in cold),
                               cold_peak_mib=max(r["peak_mib"] for r in cold),
                               warm_peak_mib=max(r["peak_mib"] for r in warm) if warm else None,
                               peak_mib=max(max(r["peak_mib"], r["startup_peak_mib"]) for r in group)))
    paired = []
    for placement in ("resident", "offloaded"):
        for block in (1, 2):
            times = {}
            for policy in ("djinn-omission", "djinn-shared"):
                times[policy] = median(r["elapsed_ms"] for r in groups[placement, policy, None]
                                       if r["block"] == block and r["episode"] > 0)
            paired.append(dict(placement=placement, block=block, medians_ms=times,
                               omission_over_reference=times["djinn-omission"] / times["djinn-shared"]))
    qualification = {}
    for placement in ("resident", "offloaded"):
        q = root / "qualification" / placement
        audit = json.loads((q / "audit.json").read_text())
        assert audit["passed"] and len(audit["trials"]) == 2
        for trial in audit["trials"]:
            assert trial["passed"]
            ready = json.loads((q / trial["trial"] / "ready.json").read_text())
            assert ready["model_positions"] and ready["omit_model_positions"] == (ready["arm"] == "djinn")
        qualification[placement] = dict(checks={t["trial"]: t["passed_checks"] for t in audit["trials"]},
                                         correction_transfers=correction_transfers(q / "djinn-1/events.jsonl"))
    return dict(qualification=qualification, aggregates=aggregates, paired_warm_workflows=paired, episodes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="contains campaign/ and qualification/")
    print(json.dumps(summarize(parser.parse_args().root), indent=2))
