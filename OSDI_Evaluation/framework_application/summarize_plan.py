"""Audit and reduce the fixed reusable-plan application campaign."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def reduce(root):
    manifest = json.loads((root / "manifest.json").read_text())
    variant = manifest.get("variant", "plan")
    fixture = Path(manifest["fixture"])
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == manifest["fixture_sha256"]
    for name, digest in manifest["source"].items():
        assert hashlib.sha256((root / "source" / name).read_bytes()).hexdigest() == digest
    acquisitions = json.loads((root / "acquisitions.json").read_text())
    assert [a["name"] for a in acquisitions] == ["native1", "group1", "plan1", "plan2", "group2", "native2", "group_profile", "plan_profile"]
    assert all(a["returncode"] == 0 for a in acquisitions)
    rows = []
    for number in (1, 2):
        native = json.loads((root / f"native{number}" / "result.json").read_text())
        assert native["repeats"] == 12 and native["warmup"] == 2
        assert Path(native["fixture"]) == fixture
        assert native["equivalence"]["passed"] and native["equivalence"]["every_return_checked"]
        checks = native["equivalence"]["checks"]
        expected_checks = {(arm, owner, episode) for arm in ("central", "local_native")
                           for owner in (0, 1) for episode in range(14)}
        expected_checks.add(("central", 1, "post_owner_0_close"))
        assert len(checks) == len(expected_checks)
        assert {(c["arm"], c["owner"], c["episode"]) for c in checks} == expected_checks
        assert all(c["selected_matches"] and c["scores_vs_reference"]["torch_equal"]
                   and c["output_vs_reference"]["torch_equal"] for c in checks)
        for arm in ("central", "local_native"):
            assert len(native[arm]["clients"]) == 2
            samples = [v for c in native[arm]["clients"] for v in c["timing"]["samples_ms"]]
            assert len(samples) == 24
            assert all(math.isfinite(v) and v >= 0 for v in samples)
            rows.append(dict(run=number, arm=arm, count=len(samples), median_ms=statistics.median(samples)))
        central = next(r["median_ms"] for r in rows if r["run"] == number and r["arm"] == "central")
        for arm in ("group", "plan"):
            report = json.loads((root / f"{arm}{number}" / "report.json").read_text())
            assert report["execution"] == (variant if arm == "plan" else arm) and report["iterations"] == 12 and report["warmup"] == 2
            assert Path(report["fixture"]) == fixture
            assert report["passed"] and report["cleanup_clear"] and report["shared_storage_ids_match"]
            assert report["exitcodes"] == [0, 0]
            assert len(report["clients"]) == len({c["pid"] for c in report["clients"]}) == 2
            assert {c["client"] for c in report["clients"]} == {0, 1}
            for c in report["clients"]:
                assert not c["cuda_initialized"] and c["alias_survived_base_release"]
                assert set(c["retained_inputs_unchanged"]) == {"donor", "recipient"}
                assert all(c["retained_inputs_unchanged"].values())
                assert len(c["episodes"]) == 12 and len(c["warmup_episodes"]) == 2
                assert len(c["handle_samples"]) == 14 and set(c["handle_samples"]) == {8}
                if c["client"] == 1:
                    assert set(c["shared_survival_after_publisher_close"]) == {"weight", "mask"}
                    assert all(c["shared_survival_after_publisher_close"].values())
                if arm == "plan":
                    assert c["captured_apply_heads"] == [c["selected_expected"]]
                    assert c["warmup_episodes"][0]["selection_capture_ms"] > 0
                    assert all(e["selection_capture_ms"] == 0 for e in c["episodes"])
                for e in c["episodes"] + c["warmup_episodes"]:
                    assert e["score_equal"] and e["output_equal"] and e["selected_head"] == c["selected_expected"]
                    assert e["application_rpc_count"] == (2 if arm == "plan" and variant in ("observe", "cached") else 6)
            assert all(report["cleanup_stats"][k] == 0 for k in (
                "handles", "unique_tensor_bytes", "resident_tensor_bytes", "parked_tensor_bytes", "host_reserved_bytes", "shared_storages"))
            episodes = [e for c in report["clients"] for e in c["episodes"]]
            samples = [e["complete_episode_ms"] + e["release_cleanup_ms"] for e in episodes]
            assert all(math.isfinite(v) and v >= 0 for v in samples)
            median = statistics.median(samples)
            stage_keys = ("diagnosis_group_ms", "score_materialize_ms", "diagnosis_release_ms", "application_group_ms", "output_materialize_ms", "release_cleanup_ms")
            rows.append(dict(run=number, arm=arm, count=len(samples), median_ms=median,
                max_ms=max(samples), additional_vs_central_ms=median-central,
                interaction_gate=median<=100, added_cost_gate=median-central<=20,
                mean_framed_bytes=statistics.mean(sum(e["application_traffic"].values()) for e in episodes),
                stage_mean_ms={k: statistics.mean(e[k] for e in episodes) for k in stage_keys},
                diagnosis_capture_ms=[c["diagnosis_capture_ms"] for c in report["clients"]],
                first_selection_capture_ms=[c["warmup_episodes"][0]["selection_capture_ms"] for c in report["clients"]]))
    return dict(rows=rows, variant=variant, measured_episodes=sum(r["count"] for r in rows), exact=True,
                plan_cost_gate=all(r["added_cost_gate"] and r["interaction_gate"] for r in rows if r["arm"] == "plan"),
                per_episode_physical_peak_qualified=False, full_transformer=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = reduce(args.root)
    (args.root / "SUMMARY.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
