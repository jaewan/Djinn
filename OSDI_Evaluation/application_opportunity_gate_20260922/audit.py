"""Independently re-read the bounded native gate's stored evidence."""
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    packet = Path("artifacts/application_opportunity_gate_20260922")
    seal = json.loads((packet / "SOURCE_SEAL.json").read_text())
    mismatches = [name for name, expected in seal["files"].items()
                  if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected]
    assert not mismatches, mismatches
    result = json.loads((packet / "native_v1/RESULT.json").read_text())
    command = json.loads((packet / "native_v1/COMMAND.json").read_text())
    assert seal["sealed_utc"] < command["utc"]
    assert command["cuda_visible_devices"] == "-1"
    assert command["affinity"] == list(range(16))
    assert result["status"] == "PASS_NATIVE_STATE_AND_FLOW_SCREEN"
    native = result["arms"]["native"]
    detached = result["arms"]["detach_wildtype_constants"]
    output_checks = {}
    with np.load(packet / "native_v1/native.npz") as a, np.load(
            packet / "native_v1/detach_wildtype_constants.npz") as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            output_checks[key] = bool(np.array_equal(a[key], b[key]))
            assert output_checks[key], key
        for key, raw_key in (("chains", "history_digest"), ("scores", "score_history_digest")):
            for data, record in ((a, native), (b, detached)):
                assert hashlib.sha256(data[key].tobytes()).hexdigest() == record[raw_key]
        assert a["chains"].shape == (20, 1, 237, 20)
        assert np.isfinite(a["scores"]).all()
    assert native["gradients"] == detached["gradients"]
    assert len(native["gradients"]) == 40
    for arm in (native, detached):
        assert arm["model_unchanged"]
        assert len([e for e in arm["events"] if e["kind"] == "score"]) == 40
        assert len([e for e in arm["events"] if e["kind"] == "gradient"]) == 40
        for phase in ("initialized", "returned"):
            c = arm[phase]
            assert not c["unavailable_saved_fields"]
            assert sum(x["bytes"] for x in c["private_storage_inventory"]) == c["private_reachable_unique_bytes"]
    assert detached["returned"]["autograd_nodes"] == 0
    assert native["returned"]["autograd_nodes"] == 551
    inventory = detached["returned"]["private_storage_inventory"]
    categories = {}
    for x in inventory:
        p = x["path"]
        if "rotary_embeddings" in p:
            label = "shared_derived_rotary_cache"
        elif "word_embeddings.one_hots" in p:
            label = "latest_input_scratch"
        elif "expert_to_canonical_order" in p:
            label = "immutable_alphabet_map"
        elif "variant_scoring.wt_score_cache" in p or p.endswith("._wt_oh"):
            label = "wildtype_constants"
        elif p in ("root.chains_oh", "root.wt_oh"):
            label = "current_and_initial_chain"
        elif "history" in p:
            label = "native_cpu_history"
        else:
            raise AssertionError(p)
        categories[label] = categories.get(label, 0) + x["bytes"]
    assert sum(categories.values()) == 695708
    assert categories["native_cpu_history"] == detached["history_payload_bytes"] == 379280
    audit = {"status": "PASS", "sealed_files": len(seal["files"]),
             "source_mismatches": mismatches, "source_seal_precedes_acquisition": True,
             "npz_exact_checks": output_checks, "gradient_digest_matches": 40,
             "detached_final_backing_categories": categories,
             "limits": ["CPU application-root tensor census, not GPU residency or peak memory",
                        "No independent client-process, remote-service or deployment-arrival acquisition",
                        "Native output equivalence, not biological quality"]}
    (packet / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
