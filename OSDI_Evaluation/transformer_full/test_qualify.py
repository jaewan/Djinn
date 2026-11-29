"""Adversarial evidence controls: incomplete/altered packets must not qualify."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from .audit_qualification import AuditError, DEFAULT_WORKLOAD_MODULE, audit_campaign


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def mutate(path, function):
    value = json.loads(path.read_text())
    function(value)
    write(path, value)


@pytest.fixture
def packet(tmp_path):
    root = tmp_path / "packet"
    root.mkdir()
    variants = ["a", "b", "c"]
    oracle = {"selections": {v: [[0, 0], [1, 1], [2, 2]] for v in variants},
              "full_logits_sha256": {v: hashlib.sha256(v.encode()).hexdigest() for v in variants}}
    write(root / "CONTRACT.json", dict(counts=[1, 2], iterations=2, repeats=1,
                                      variants=variants, gpu_budget_mib=2048))
    write(root / "oracle.json", oracle)
    source = b"frozen executable source\n"
    write(root / "SOURCE_MANIFEST.json", {"program.py": hashlib.sha256(source).hexdigest()})
    with tarfile.open(root / "source.tar.gz", "w:gz") as archive:
        member = tarfile.TarInfo("program.py")
        member.size = len(source)
        archive.addfile(member, io.BytesIO(source))
    inputs = {}
    for name in ("head_patching_protocol.json", "model.safetensors"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        inputs[str(path)] = dict(bytes=path.stat().st_size,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write(root / "INPUT_MANIFEST.json", inputs)
    write(root / "ENVIRONMENT.json", {"packages": {name: "pinned" for name in
                                                   ("torch", "transformers", "numpy", "psutil")}})
    for count in (1, 2):
        for arm in ("djinn", "central"):
            cell = root / f"r0-n{count}-{arm}"
            write(cell / "config.json", dict(arm=arm, clients=count, iterations=2,
                                             variants=variants[:count], gpu_budget_mib=2048,
                                             gpu_reserve_mib=64))
            all_rows, medians = [], []
            for identity in range(count):
                variant = variants[identity]
                checked = dict(tolerance_pass=True, full_logits_bitwise_exact=True,
                               repeated_result_identity=True, full_logits_sha256=oracle["full_logits_sha256"][variant],
                               max_abs_error=0.0, bitwise_exact=True)
                rows = []
                offers = []
                for iteration in range(2):
                    start = 10_000_000_000 + iteration * 20_000_000 + identity * 2_000_000
                    offers.append(dict(iteration=iteration, monotonic_ns=start - 1))
                    rows.append(dict(iteration=iteration, started_ns=start, received_ns=start + 10_000_000,
                                     turn_ms=10.0, exploration_ms=8.0, decision_and_binding_ms=0.5,
                                     composite_ms=1.5, validation_ms=0.1, exploration_match=True,
                                     baseline_match=True, baseline_max_abs_error=0.0,
                                     exploration_max_abs_error=0.0,
                                     selection=oracle["selections"][variant], **checked))
                survivor = 20_000_000_000 + identity * 100_000_000
                client = dict(arm=arm, client_id=identity, participants=count, variant=variant,
                              cuda_initialized=False, baseline_match=True, count=2, rows=rows,
                              cold_check=checked, survivor_check=checked,
                              lifecycle_started_ns=1_000_000_000, ready_ns=4_000_000_000,
                              survivor_started_ns=survivor, survivor_ended_ns=survivor + 10_000_000,
                              close_started_ns=survivor + 11_000_000, close_completed_ns=survivor + 12_000_000,
                              client_model_preparation_ms=1000.0, model_attach_ms=1000.0,
                              input_capture_certification_ms=1000.0, close_ms=1.0,
                              lifecycle_wall_ms=(survivor + 12_000_000 - 1_000_000_000)/1e6,
                              lifecycle_includes_coordination_wait=True, median_ms=10.0, max_ms=10.0)
                write(cell / f"client-{identity}.json", client)
                for prefix in ("progress", "measured"):
                    write(cell / "coordination" / f"{prefix}-{identity}.json", dict(rows=rows))
                (cell / "coordination" / f"offers-{identity}.jsonl").write_text(
                    "\n".join(json.dumps(offer) for offer in offers) + "\n")
                all_rows.extend(rows)
                medians.append(10.0)
            if arm == "djinn":
                write(cell / "capabilities.json", dict(cuda_initialized=False))
                write(cell / "coordination/publisher-closed.json", dict(closed_ns=5_000_000_000))
                write(cell / "drain.json", dict(cuda_initialized=False, stats={name: 0 for name in
                    ("handles", "unique_tensor_bytes", "resident_tensor_bytes", "parked_tensor_bytes",
                     "host_reserved_bytes", "shared_storages")}))
            else:
                write(cell / "drain.json", dict(sessions=0, handles=0, plans=0, private_tensor_bytes=0,
                                                model_bytes=500, unique_tensor_bytes=500))
            window = (max(row["received_ns"] for row in all_rows)
                      - min(row["started_ns"] for row in all_rows)) / 1e6
            write(cell / "RESULT.json", dict(passed=True, arm=arm, clients=count, source_unchanged=True,
                planned_offers=count*2, offers=count*2, completions=count*2, recorded_completions=count*2,
                incomplete_offers=0, survivor_checks=count,
                process_returncodes=[-15] + [0] * (count + (1 if arm == "djinn" else 0)),
                measured_turn_window_ms=window, useful_turns_per_second=count*2*1000/window,
                median_ms=10.0, max_ms=10.0, per_client_median_ms=medians, cohort_acquisition_ms=50.0))
            target = (2048 - 64) * 1024**2
            initial = dict(target_free_bytes=target, calibrated_free_bytes=target + 100)
            write(cell / "pressure_initial.json", initial)
            write(cell / "pressure.json", dict(**initial, ballast_held=True,
                samples=[dict(time=1.0, free_bytes=target + 100), dict(time=2.0, free_bytes=target - 1000)],
                min_sampled_free_bytes=target - 1000, max_sampled_free_bytes=target + 100))
    return root


def test_complete_matrix_counts_and_actual_windows(packet):
    audit = audit_campaign(packet)
    assert audit["passed"], audit["errors"]
    assert audit["validated_cells"] == audit["expected_cells"] == 4
    assert audit["offers"] == audit["planned_offers"] == audit["recorded_completions"] == 12
    assert audit["cells"][2]["measured_turn_window_ms"] == 32.0


def test_missing_cell_does_not_shrink_denominator(packet):
    import shutil
    shutil.rmtree(packet / "r0-n2-central")
    audit = audit_campaign(packet)
    assert not audit["passed"]
    assert audit["planned_offers"] == 12 and audit["offers"] == 8
    assert audit["unoffered_planned_turns"] == 4


def test_refused_offer_survives_missing_final_client_and_forged_summary(packet):
    cell = packet / "r0-n1-djinn"
    (cell / "client-0.json").unlink()
    mutate(cell / "coordination/progress-0.json", lambda value: value["rows"].pop())
    # The RESULT still falsely says all offers completed. Raw ledgers prevail.
    audit = audit_campaign(packet)
    assert not audit["passed"]
    assert audit["offers"] == 12 and audit["recorded_completions"] == 11
    assert audit["incomplete_offers"] == 1


@pytest.mark.parametrize("fault", ["digest", "selection", "alias", "exploration", "cuda", "survivor_order",
                                  "cleanup", "window", "source_drift", "pressure", "process_alive"])
def test_forged_success_cannot_hide_scientific_or_lifecycle_failure(packet, fault):
    cell = packet / "r0-n2-djinn"
    client_path = cell / "client-1.json"
    if fault in ("digest", "selection", "alias", "exploration"):
        def alter(client):
            row = client["rows"][0]
            if fault == "digest":
                row["full_logits_sha256"] = "0" * 64
            elif fault == "selection":
                row["selection"] = [[0, 0], [0, 1], [0, 2]]
            elif fault == "alias":
                row["repeated_result_identity"] = False
            else:
                row["exploration_match"] = False
        mutate(client_path, alter)
        # Alter all local copies consistently: the oracle/contract must catch it.
        rows = json.loads(client_path.read_text())["rows"]
        for prefix in ("progress", "measured"):
            write(cell / "coordination" / f"{prefix}-1.json", dict(rows=rows))
    elif fault == "cuda":
        mutate(client_path, lambda value: value.update(cuda_initialized=True))
    elif fault == "survivor_order":
        mutate(client_path, lambda value: value.update(survivor_started_ns=19_000_000_000))
    elif fault == "cleanup":
        mutate(cell / "drain.json", lambda value: value["stats"].update(handles=1))
    elif fault == "window":
        mutate(cell / "RESULT.json", lambda value: value.update(measured_turn_window_ms=1.0))
    elif fault == "source_drift":
        mutate(cell / "RESULT.json", lambda value: value.update(source_unchanged=False))
    elif fault == "pressure":
        mutate(cell / "pressure_initial.json", lambda value: value.update(target_free_bytes=123))
    else:
        mutate(cell / "RESULT.json", lambda value: value["process_returncodes"].__setitem__(0, None))
    assert not audit_campaign(packet)["passed"]


def test_archive_hash_and_input_content_are_checked(packet):
    mutate(packet / "SOURCE_MANIFEST.json", lambda value: value.update({"program.py": "0" * 64}))
    assert not audit_campaign(packet)["passed"]


def test_same_size_model_replacement_is_detected(packet):
    identity = json.loads((packet / "INPUT_MANIFEST.json").read_text())
    model = next(Path(name) for name in identity if name.endswith(".safetensors"))
    model.write_bytes(b"x" * model.stat().st_size)
    assert not audit_campaign(packet)["passed"]


def test_extra_client_outputs_or_reduced_counts_cannot_redefine_contract(packet):
    cell = packet / "r0-n2-central"
    mutate(cell / "config.json", lambda value: value.update(clients=1, iterations=4))
    mutate(cell / "RESULT.json", lambda value: value.update(clients=1))
    assert not audit_campaign(packet)["passed"]


def test_unexpected_client_offers_are_counted_and_rejected(packet):
    ledger = packet / "r0-n1-central/coordination/offers-99.jsonl"
    ledger.write_text(json.dumps(dict(iteration=0, monotonic_ns=1)) + "\n")
    audit = audit_campaign(packet)
    assert not audit["passed"]
    assert audit["offers"] == 13


def test_central_only_full_batch_uses_declared_arm_denominator(packet):
    import shutil
    module = "OSDI_Evaluation.transformer_full.heldout_composition_20260922"
    mutate(packet / "CONTRACT.json", lambda value: value.update(
        arms=["central"], batch_heads=144, workload_module=module))
    for count in (1, 2):
        shutil.rmtree(packet / f"r0-n{count}-djinn")
        mutate(packet / f"r0-n{count}-central/config.json", lambda value: value.update(
            batch_heads=144, workload_module=module))
    audit = audit_campaign(packet)
    assert audit["passed"], audit["errors"]
    assert audit["arms"] == ["central"]
    assert audit["batch_heads"] == 144 and audit["workload_module"] == module
    assert audit["expected_cells"] == audit["validated_cells"] == 2
    assert audit["planned_offers"] == audit["offers"] == audit["recorded_completions"] == 6


def test_explicit_both_arms_still_requires_the_whole_matrix(packet):
    import shutil
    mutate(packet / "CONTRACT.json", lambda value: value.update(arms=["central", "djinn"]))
    shutil.rmtree(packet / "r0-n2-djinn")
    audit = audit_campaign(packet)
    assert not audit["passed"]
    assert audit["expected_cells"] == 4 and audit["planned_offers"] == 12


@pytest.mark.parametrize("arms", [[], ["djinn", "djinn"], ["central", "unknown"], "central", None, [1]])
def test_invalid_arm_contract_is_rejected(packet, arms):
    mutate(packet / "CONTRACT.json", lambda value: value.update(arms=arms))
    with pytest.raises(AuditError, match="campaign arms"):
        audit_campaign(packet)


@pytest.mark.parametrize("field,value", [
    ("batch_heads", 144),
    ("workload_module", "OSDI_Evaluation.transformer_full.heldout_composition_20260922"),
])
def test_cell_cannot_change_batch_or_program_while_reusing_results(packet, field, value):
    mutate(packet / "r0-n1-central/config.json", lambda config: config.update({field: value}))
    audit = audit_campaign(packet)
    assert not audit["passed"]
    assert any(field in error for error in audit["errors"])


@pytest.mark.parametrize("field,value", [("batch_heads", 6), ("workload_module", DEFAULT_WORKLOAD_MODULE)])
def test_new_explicit_contract_fields_cannot_be_omitted_by_cells(packet, field, value):
    mutate(packet / "CONTRACT.json", lambda config: config.update({field: value}))
    assert not audit_campaign(packet)["passed"]


@pytest.mark.parametrize("field,value", [("batch_heads", 5), ("batch_heads", True),
                                          ("workload_module", ""), ("workload_module", "bad/module")])
def test_invalid_batch_or_module_contract_is_rejected(packet, field, value):
    mutate(packet / "CONTRACT.json", lambda config: config.update({field: value}))
    with pytest.raises(AuditError):
        audit_campaign(packet)


def add_postfreeze_proof(packet):
    worker = "djinn/server/example.py"
    module = "OSDI_Evaluation.transformer_full.new_client"
    client = module.replace(".", "/") + ".py"
    source = {worker: b"original generic worker\n", client: b"new client only\n"}
    manifest = {name: hashlib.sha256(value).hexdigest() for name, value in source.items()}
    write(packet / "SOURCE_MANIFEST.json", manifest)
    with tarfile.open(packet / "source.tar.gz", "w:gz") as archive:
        for name, value in source.items():
            member = tarfile.TarInfo(name)
            member.size = len(value)
            archive.addfile(member, io.BytesIO(value))
    baseline = packet.parent / "baseline_manifest.json"
    write(baseline, {worker: manifest[worker]})
    before_path = packet / "WORKER_SOURCE_BEFORE.json"
    client_absolute = str(packet.parent / client)
    write(before_path, dict(frozen_cohort_manifest=str(baseline),
        frozen_cohort_manifest_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        worker_sources={worker: manifest[worker]}, worker_file_count=1,
        client_module_existed=False, new_client_module=client_absolute,
        cohort_manifest_mtime_ns=50, recorded_unix_ns=100))
    write(packet / "CLIENT_SOURCE_AFTER.json", dict(
        before_record_sha256=hashlib.sha256(before_path.read_bytes()).hexdigest(),
        module=client_absolute, module_sha256=manifest[client], module_mtime_ns=200,
        recorded_unix_ns=300))
    mutate(packet / "CONTRACT.json", lambda value: value.update(workload_module=module))
    for config in packet.glob("r*-n*-*/config.json"):
        mutate(config, lambda value: value.update(workload_module=module))


def test_original_postfreeze_records_bind_unchanged_worker_and_new_client(packet):
    add_postfreeze_proof(packet)
    report = audit_campaign(packet)
    assert report["passed"], report["errors"]
    proof = report["postfreeze_identity"]
    assert proof["verified"] and proof["unchanged_worker_files"] == 1
    assert proof["timestamp_order_verified"]


@pytest.mark.parametrize("fault", ["worker", "baseline", "before_bytes", "client", "ordering", "missing_pair"])
def test_postfreeze_claim_cannot_survive_changed_or_unbound_sources(packet, fault):
    add_postfreeze_proof(packet)
    if fault == "worker":
        mutate(packet / "SOURCE_MANIFEST.json", lambda value: value.update({"djinn/server/example.py": "0" * 64}))
    elif fault == "baseline":
        (packet.parent / "baseline_manifest.json").write_text("{}")
    elif fault == "before_bytes":
        with (packet / "WORKER_SOURCE_BEFORE.json").open("a") as stream:
            stream.write("\n")
    elif fault == "client":
        mutate(packet / "CLIENT_SOURCE_AFTER.json", lambda value: value.update(module_sha256="0" * 64))
    elif fault == "ordering":
        mutate(packet / "CLIENT_SOURCE_AFTER.json", lambda value: value.update(module_mtime_ns=99))
    else:
        (packet / "CLIENT_SOURCE_AFTER.json").unlink()
    report = audit_campaign(packet)
    assert not report["passed"]
    assert any("post-freeze identity" in error for error in report["errors"])
