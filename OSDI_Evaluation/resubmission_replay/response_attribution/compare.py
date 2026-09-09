"""Describe one accepted legacy/candidate pair; never infer significance."""
import argparse
from pathlib import Path

from OSDI_Evaluation.resubmission_continuation import evidence
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support


def compare(legacy, candidate, out):
    rows, specs, sources, inputs = {}, [], [], {}
    for variant, audit in (("legacy", legacy), ("single_join", candidate)):
        audit = Path(audit).resolve()
        evidence.verify(audit)
        completion = support.read_json(audit / "completion.json")
        reduced = support.read_json(audit / "reduction.json")
        if (completion["accepted"] is not True or reduced["accepted"] is not True
                or reduced["capture_custody_qualified"] is not True
                or reduced["variant"] != variant
                or not all(c["passed"] for c in reduced["checks"])):
            raise ValueError("independent full-output/trace/custody acceptance required")
        root = Path(completion["capture"])
        if evidence.digest(root / "manifest.json") != completion["capture_manifest_sha256"]:
            raise ValueError("accepted acquisition seal changed")
        spec = support.read_json(root / "diagnostic_spec.json")
        if spec.pop("variant") != variant:
            raise ValueError("variant differs from accepted audit")
        specs.append(spec)
        source = support.read_json(root / "source_manifest.json")
        sources.append({r["original"]: r["sha256"] for r in source["files"]})
        cases = [ep for ep in reduced["episodes"] if ep["warmup"] is False]
        if len(cases) != 1 or cases[0]["cut_count"] != 39 or len(cases[0]["returns"]) != 5:
            raise ValueError("one accepted five-output case required")
        ep = cases[0]
        keys = ("serialize_ms", "serialize_tensor_inclusive_ms", "executor_cpu_completed_ms",
            "serialize_end_to_write_start_ms", "worker_write_enqueue_ms", "client_response_hash_ms", "client_decode_ms")
        rows[variant] = {"episode_ms": ep["episode_ms"], "operation_ms": ep["operation_ms"],
            "observed_client_peak_rss_bytes": ep["observed_client_peak_rss_bytes"],
            "separate_stage_sums_ms": {key: sum(r[key] for r in ep["returns"]) for key in keys}}
        inputs[variant] = {"audit": str(audit), "audit_manifest_sha256": evidence.digest(audit / "manifest.json"),
            "capture": str(root), "capture_manifest_sha256": completion["capture_manifest_sha256"],
            "reader_sha256": completion["reader_sha256"]}
    if specs[0] != specs[1] or inputs["legacy"]["reader_sha256"] != inputs["single_join"]["reader_sha256"]:
        raise ValueError("prospective workload/resources or independent reader differed")
    if set(sources[0]) != set(sources[1]):
        raise ValueError("captured source inventory differs")
    changed = [name for name in sources[0] if sources[0][name] != sources[1][name]]
    if changed != [str(support.REPO / "djinn/core/model_execution_serializer.py")]:
        raise ValueError("more than the selected serializer source changed: " + repr(changed))
    a, b = rows["legacy"], rows["single_join"]
    result = {"schema": "r9ah-observed-pair/1", "accepted": True, "inputs": inputs, "arms": rows,
        "changed_source_files": changed, "observed_episode_reduction_fraction": 1-b["episode_ms"]/a["episode_ms"],
        "observed_serialization_reduction_fraction": 1-b["separate_stage_sums_ms"]["serialize_ms"]/a["separate_stage_sums_ms"]["serialize_ms"],
        "per_operation_candidate_over_legacy": {k: b["operation_ms"][k]/v for k,v in a["operation_ms"].items()},
        "statistical_significance": False, "clean_uninstrumented_pilot": False,
        "baseline_comparison_rerun": False, "full_matrix_rerun": False,
        "interpretation": "One legacy-first traced pair. Stage sums overlap/nest and must not be added together. "
            "Observed reduction is not a robust speedup estimate; one return worsened. No new resource/capacity/application claim."}
    support.snapshot(out, extra=[Path(__file__)])
    support.write_json(Path(out) / "comparison.json", result)
    boundary = support.source_boundary(out)
    support.write_json(Path(out) / "source_boundary.json", boundary)
    if not boundary["unchanged"]:
        raise RuntimeError("comparison source changed before closure")
    evidence.seal(out)
    print({"accepted": True, "episode_reduction_fraction": result["observed_episode_reduction_fraction"],
           "serialization_reduction_fraction": result["observed_serialization_reduction_fraction"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "candidate", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.legacy, args.candidate, args.out)


if __name__ == "__main__":
    main()
