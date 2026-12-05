"""Reduce the fresh-process reload probes, retaining refused and skipped offers."""
import argparse
import json
from pathlib import Path


def summarize(root):
    cases = []
    paired = []
    for placement in ("resident", "offloaded"):
        for name in ("1536", "1536-park", "1000", "1000-park", "900", "900-park", "900-drain"):
            path = root / f"{placement}-{name}.json"
            data = json.loads(path.read_text())
            rows = {r["operation"]: r for r in data["samples"]}
            assert data["old_predictor_collected"]
            if not data.get("drained"):
                assert data["read_done_at_close"] and rows["alice_replay"]["verified_masks"] == 1
                assert rows["export_old_session"]["code"] == "model_generation_required"
                assert rows["third_generation_while_pinned"]["code"] == "generation_capacity"
            cases.append(dict(file=path.name, placement=placement, cap_mib=data["cap_mib"],
                              mode="drain" if data.get("drained") else "park" if data["parked"] else "hold",
                              peak_mib=max(r["peak_bytes"] for r in rows.values())/2**20,
                              parked_bytes=rows.get("park_alice", {}).get("moved_bytes", 0),
                              bob_open=rows["bob_open"]["status"], alice_correct=rows["alice_correct"]["status"],
                              bob_retry=rows.get("bob_retry_after_alice_close", {}).get("status"),
                              failures={name:r.get("code",r["status"]) for name,r in rows.items()
                                        if r["status"] != "ok"}))
        for policy in ("park", "hold"):
            totals = dict(bob_open=0, bob_preview=0, bob_track=0, alice_correction=0, both_tracks=0)
            for block in (1, 2):
                data = json.loads((root / f"{placement}-1000-live-{policy}-{block}.json").read_text())
                rows = {r["operation"]: r for r in data["samples"]}
                assert data["peer_work"] and data["old_predictor_collected"]
                for key, name in (("bob_open","bob_open"), ("bob_preview","bob_live_preview"),
                                  ("bob_track","bob_live_track"), ("alice_correction","alice_correct")):
                    totals[key] += rows[name]["status"] == "ok"
                totals["both_tracks"] += all(rows[k]["status"] == "ok"
                                             for k in ("bob_live_track", "alice_live_track"))
            paired.append(dict(placement=placement, cap_mib=1000, policy=policy, workers=2, **totals))
    return {"reload_cases": cases, "live_work": paired}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2))
