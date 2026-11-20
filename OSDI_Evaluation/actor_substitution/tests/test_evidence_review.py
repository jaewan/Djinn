"""Independent evidence defect plants; no production or actor-core imports.

The local native double only checks the generic H1 runner's ability to reject
specific wrong semantics. Its simulated park is not backend qualification.
Neither real backend nor H4 is executed here.
"""
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest
import torch

from OSDI_Evaluation.actor_substitution.contract import (
    EvidenceFailure, REQUIRED_COMMON, REQUIRED_BOTH, file_sha256, verify_source_manifest,
    archive_source, verify_source_archive,
)
from OSDI_Evaluation.actor_substitution import validate as evidence_validator
from OSDI_Evaluation.actor_substitution import reduce as evidence_reducer
from OSDI_Evaluation.actor_substitution.oracle import native_reference, tensor_record
from OSDI_Evaluation.actor_substitution.runner_cpu import execute_history
from OSDI_Evaluation.actor_substitution.validate import validate_history, validate_probe


ARTIFACT = Path(__file__).resolve().parents[3] / "artifacts" / "actor_substitution_20260929"


def h1():
    return json.loads((ARTIFACT / "HISTORIES_PUBLIC.json").read_text())["histories"][0]


class NativeH1Double:
    """Minimal runner test fixture, deliberately unrelated to either core."""

    def __init__(self, *, isolated_views=False, alias_snapshots=False):
        self.isolated_views = isolated_views
        self.alias_snapshots = alias_snapshots
        self.owners, self.parked = set(), set()
        self.handles, self.capabilities, self.versions = {}, {}, {}
        self.next_handle = 0

    @staticmethod
    def token(value):
        return value.untyped_storage()._cdata

    def install(self, owner, value):
        self.next_handle += 1
        handle = f"fixture:{self.next_handle}"
        self.handles[handle] = owner, value
        self.versions.setdefault(self.token(value), 0)
        return handle

    def get(self, owner, handle):
        actual_owner, value = self.handles[handle]
        assert actual_owner == owner
        return value

    def sweep(self):
        live = {self.token(value) for _, value in self.handles.values()}
        self.parked.intersection_update(live)
        self.versions = {k: v for k, v in self.versions.items() if k in live}
        self.capabilities = {k: v for k, v in self.capabilities.items() if self.token(v) in live}

    def open(self, owner):
        self.owners.add(owner)

    def publish_shared(self, owner, value):
        value = value.clone()
        capability = "fixture_shared"
        self.capabilities[capability] = value
        return self.install(owner, value), capability

    def attach(self, owner, capability):
        return self.install(owner, self.capabilities[capability])

    def private_clone(self, owner, handle):
        return self.install(owner, self.get(owner, handle).clone())

    def view(self, owner, handle, kind, *, start=None, stop=None):
        value = self.get(owner, handle)
        view = value.t() if kind == "transpose" else value[start:stop]
        if self.isolated_views:
            view = view.clone()
        return self.install(owner, view)

    def mutate(self, owner, writes, *, fault=None):
        assert fault is None  # H1 only: this fixture does not pretend rollback.
        for handle, delta in writes:
            value = self.get(owner, handle)
            self.parked.discard(self.token(value))
            value.add_(delta)
            self.versions[self.token(value)] += 1

    def observe(self, owner, handle):
        value = self.get(owner, handle)
        self.parked.discard(self.token(value))
        if self.alias_snapshots:
            return value.detach().cpu()
        return value.detach().clone(memory_format=torch.contiguous_format)

    def metadata(self, owner, handle):
        value = self.get(owner, handle)
        return dict(shape=list(value.shape), stride=list(value.stride()),
                    offset=value.storage_offset(), version=self.versions[self.token(value)],
                    parked=self.token(value) in self.parked)

    def park(self, owner):
        shared = {self.token(value) for value in self.capabilities.values()}
        self.parked.update(self.token(value) for actual, value in self.handles.values()
                           if actual == owner and self.token(value) not in shared)
        return {"simulation": "native-runner-fixture-only"}

    def release(self, owner, handle):
        self.get(owner, handle)
        del self.handles[handle]
        self.sweep()

    def close(self, owner):
        self.handles = {h: pair for h, pair in self.handles.items() if pair[0] != owner}
        self.owners.remove(owner)
        self.sweep()

    def inventory(self):
        backing = {self.token(value): value.untyped_storage().nbytes()
                   for _, value in self.handles.values()}
        return dict(owners=len(self.owners), handles=len(self.handles), backings=len(backing),
                    resident_bytes=sum(n for k, n in backing.items() if k not in self.parked),
                    parked_bytes=sum(n for k, n in backing.items() if k in self.parked),
                    pending_response_bytes=0)


def test_generic_h1_accepts_native_live_views_and_owned_snapshots():
    result = execute_history(NativeH1Double(), h1())
    assert result["status"] == "passed", result.get("failure")


def test_native_delivery_reference_captures_source_before_owner_close():
    histories = json.loads((ARTIFACT / "HISTORIES_PUBLIC.json").read_text())["histories"]
    expected = tensor_record(torch.arange(16, dtype=torch.float32).reshape(4, 4))
    for history in histories:
        if history["id"].startswith("H3b_"):
            assert native_reference(history)["probe_values"]["probe"] == expected


def test_offline_validator_import_does_not_load_torch_or_backend_modules():
    script = """
import importlib, json, sys
importlib.import_module('OSDI_Evaluation.actor_substitution.validate')
prefixes = ('torch', 'djinn', 'experiments.lt',
            'OSDI_Evaluation.actor_substitution.actor_core',
            'OSDI_Evaluation.actor_substitution.adapters')
bad = [name for name in sys.modules if any(name == p or name.startswith(p + '.')
                                         for p in prefixes)]
print(json.dumps(bad))
"""
    result = subprocess.run([sys.executable, "-c", script], check=True,
                            capture_output=True, text=True)
    assert json.loads(result.stdout) == []


@pytest.mark.parametrize("options,failed_op,diagnostic", [
    ({"isolated_views": True}, "observe", "wrong value at v_after_x"),
    ({"alias_snapshots": True}, "check", "snapshot changed: s"),
])
def test_generic_h1_rejects_semantic_defect_at_actual_observation(options, failed_op, diagnostic):
    result = execute_history(NativeH1Double(**options), h1())
    assert result["status"] == "failed"
    assert result["steps"][-1]["request"]["op"] == failed_op
    assert diagnostic in result["failure"]["detail"]
    assert result["failure"]["type"] == "EvidenceFailure"
    assert result["steps"][-1]["outcome"] == "success"
    assert result["counts"]["offered_steps"] == len(result["steps"])
    assert result["counts"]["evidence_failed_steps"] == 1


@pytest.mark.parametrize("damage", ["missing", "extra", "refusal", "wrong_value", "swapped_steps"])
def test_offline_history_rejects_missing_extra_or_wrong_evidence(damage):
    history = h1()
    expected = native_reference(history)
    result = execute_history(NativeH1Double(), history, expected)
    assert result["status"] == "passed"
    if damage == "missing":
        result["steps"].pop()
    elif damage == "extra":
        result["steps"].append(deepcopy(result["steps"][-1]))
    elif damage == "refusal":
        result["steps"][10]["outcome"] = "unsupported"
    elif damage == "wrong_value":
        result["steps"][11]["value"]["values"][0] += 1
    else:
        result["steps"][0], result["steps"][1] = result["steps"][1], result["steps"][0]
    with pytest.raises(EvidenceFailure):
        validate_history(history, expected, result)


def issued_report():
    names = ["work_issued", "close_submitted", "barrier_released", "completion_known",
             "commit", "custody_released", "close_accepted", "cleanup_terminal"]
    return dict(close_confirmed=True, outcome="success",
                pre_release=dict(close_pending=True, cleanup_terminal=False),
                events=[dict(name=n, t_ns=(i + 1) * 10, pid=123) for i, n in enumerate(names)])


def test_issued_use_valid_order_is_accepted():
    validate_probe({"op": "close_during_mutation"}, issued_report())


@pytest.mark.parametrize("name", ["work_issued", "close_submitted", "barrier_released",
                                  "completion_known", "custody_released", "cleanup_terminal",
                                  "close_accepted", "commit"])
@pytest.mark.parametrize("damage", ["missing", "duplicate"])
def test_issued_use_requires_every_causal_event_exactly_once(name, damage):
    report = issued_report()
    event = next(e for e in report["events"] if e["name"] == name)
    if damage == "missing":
        report["events"].remove(event)
    else:
        report["events"].append(deepcopy(event))
    with pytest.raises(EvidenceFailure, match="missing/duplicate"):
        validate_probe({"op": "close_during_mutation"}, report)


@pytest.mark.parametrize("damage", ["zero_pid", "negative_time", "equal_times",
                                    "early_custody_release", "early_accepted_close",
                                    "contradictory_outcome", "early_cleanup_flag"])
def test_issued_use_rejects_false_causality(damage):
    report = issued_report()
    by_name = {e["name"]: e for e in report["events"]}
    if damage == "zero_pid":
        report["events"][0]["pid"] = 0
    elif damage == "negative_time":
        report["events"][0]["t_ns"] = -1
    elif damage == "equal_times":
        for event in report["events"]:
            event["t_ns"] = 10
    elif damage == "early_custody_release":
        by_name["custody_released"]["t_ns"] = by_name["completion_known"]["t_ns"] - 1
    elif damage == "early_accepted_close":
        by_name["close_accepted"]["t_ns"] = by_name["commit"]["t_ns"] - 1
    elif damage == "contradictory_outcome":
        report["events"].append(dict(name="known_uncommitted", t_ns=55, pid=123))
    else:
        report["pre_release"]["cleanup_terminal"] = True
    with pytest.raises(EvidenceFailure):
        validate_probe({"op": "close_during_mutation"}, report)


def delivery_report():
    value = tensor_record(torch.arange(16, dtype=torch.float32).reshape(4, 4))
    names = ["response_custody_acquired", "close_submitted", "close_accepted",
             "cleanup_terminal", "barrier_released", "response_terminal"]
    report = dict(close_confirmed=True, outcome="success", delivered=deepcopy(value),
                  response_charged_at_pause=64, response_charged_after=0,
                  response_charged_after_close_while_paused=64,
                  events=[dict(name=n, t_ns=(i + 1) * 10, pid=123) for i, n in enumerate(names)])
    return report, value


def test_delivery_valid_early_close_preserves_actual_charge():
    report, expected = delivery_report()
    validate_probe({"op": "delivery_during_close"}, report, expected)


@pytest.mark.parametrize("damage", ["wrong_payload", "lost_charge_after_close",
                                    "retained_charge", "abandoned_with_value"])
def test_delivery_rejects_bad_bytes_and_custody(damage):
    report, expected = delivery_report()
    step = {"op": "delivery_during_close"}
    if damage == "wrong_payload":
        report["delivered"]["values"][0] += 1
    elif damage == "lost_charge_after_close":
        report["response_charged_after_close_while_paused"] = 0
    elif damage == "retained_charge":
        report["response_charged_after"] = 64
    else:
        step["abandon"] = True
        report["outcome"] = "delivery_abandoned"
    with pytest.raises(EvidenceFailure):
        validate_probe(step, report, expected)


def source_fixture(root, names):
    result = {}
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# isolated source-integrity test fixture\n")
        result[name] = file_sha256(path)
    return result


def test_h4_source_gate_rejects_vacuous_manifest(tmp_path):
    with pytest.raises(EvidenceFailure, match="empty/invalid"):
        verify_source_manifest({}, tmp_path, both_arms=True)


def test_h4_source_gate_requires_both_implementations(tmp_path):
    manifest = source_fixture(tmp_path, REQUIRED_COMMON)
    with pytest.raises(EvidenceFailure, match="incomplete required"):
        verify_source_manifest(manifest, tmp_path, both_arms=True)


def test_source_gate_rejects_changed_frozen_implementation(tmp_path):
    manifest = source_fixture(tmp_path, REQUIRED_BOTH)
    verify_source_manifest(manifest, tmp_path, both_arms=True)
    (tmp_path / "OSDI_Evaluation/actor_substitution/actor_core.py").write_text("# changed\n")
    with pytest.raises(EvidenceFailure, match="source drift"):
        verify_source_manifest(manifest, tmp_path, both_arms=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def synthetic_runtime_evidence(run, arm="actor"):
    """Unit-only fabricated provenance; never an acquired endpoint report."""
    roles = ["driver", "worker"] + (["supervisor"] if arm == "djinn" else [])
    report = {role: dict(pid=100 + index, executable="unit-only-python",
                         cuda_initialized=False, module_origins={"fixture": "/unit-only.py"},
                         wrong_checkout=[], imported_djinn_modules=[])
              for index, role in enumerate(roles)}
    records = {}
    for label in ("before_history", "after_history"):
        path = run / f"unit-only-provenance-{label}.json"
        write_json(path, report)
        records[label] = dict(path=path.name, sha256=file_sha256(path))
    return records


def evidence_packet(tmp_path):
    """Independent external commitments around synthetic H1 evidence only."""
    base, run = tmp_path / "frozen", tmp_path / "run"
    base.mkdir()
    run.mkdir()
    freeze = json.loads((ARTIFACT / "STAGE_A_FREEZE.json").read_text())
    for name in [*freeze, "STAGE_A_FREEZE.json"]:
        shutil.copy2(ARTIFACT / name, base / name)
    expected = {"H1": native_reference(h1())}
    write_json(base / "EXPECTED_FROZEN.json", expected)
    root = Path(__file__).resolve().parents[3]
    oracle_commit = dict(
        expected_sha256=file_sha256(base / "EXPECTED_FROZEN.json"),
        source={"OSDI_Evaluation/actor_substitution/oracle.py":
                file_sha256(root / "OSDI_Evaluation/actor_substitution/oracle.py")},
        inputs={name: file_sha256(base / name) for name in
                ("CONTRACT.json", "HISTORIES_PUBLIC.json", "H4.json")},
    )
    write_json(base / "ORACLE_COMMITMENT.json", oracle_commit)
    sources = {name: file_sha256(root / name) for name in REQUIRED_COMMON}
    write_json(run / "SOURCE_BEFORE.json", sources)
    write_json(run / "SOURCE_AFTER.json", sources)
    archive_source(root, sources, run / "SOURCE.tar.gz")
    write_json(run / "EXPECTED.json", expected)
    result = execute_history(NativeH1Double(), h1(), expected["H1"])
    assert result["status"] == "passed"
    result["runtime_evidence"] = synthetic_runtime_evidence(run)
    write_json(run / "RESULTS.json", [result])
    commitment = dict(arm="actor", histories=["H1"],
                      contract_sha256=file_sha256(base / "CONTRACT.json"),
                      oracle_commitment_sha256=file_sha256(base / "ORACLE_COMMITMENT.json"),
                      source_manifest_sha256=file_sha256(run / "SOURCE_BEFORE.json"),
                      source_archive_sha256=file_sha256(run / "SOURCE.tar.gz"))
    external = tmp_path / "external_run_commitment.json"
    write_json(external, commitment)
    acquisition = dict(arm="actor", histories=["H1"],
                       contract_sha256=commitment["contract_sha256"],
                       expected_sha256=file_sha256(run / "EXPECTED.json"),
                       run_commitment_sha256=file_sha256(external), cuda_client_initialized=False)
    write_json(run / "ACQUISITION.json", acquisition)
    return base / "CONTRACT.json", run, external


def invoke_validator(monkeypatch, contract, run, commitment):
    monkeypatch.setattr(sys, "argv", ["validate", "--contract", str(contract),
                                     "--run", str(run), "--commitment", str(commitment)])
    evidence_validator.main()


def test_offline_external_commitments_accept_unchanged_synthetic_h1(tmp_path, monkeypatch):
    invoke_validator(monkeypatch, *evidence_packet(tmp_path))


def test_joint_result_local_tampering_cannot_redefine_oracle(tmp_path, monkeypatch):
    contract, run, commitment = evidence_packet(tmp_path)
    expected = json.loads((run / "EXPECTED.json").read_text())
    results = json.loads((run / "RESULTS.json").read_text())
    expected["H1"]["observations"]["v_after_x"]["values"][0] += 1
    for record in results[0]["steps"]:
        if record["request"].get("observation") == "v_after_x":
            record["value"]["values"][0] += 1
    write_json(run / "EXPECTED.json", expected)
    write_json(run / "RESULTS.json", results)
    acquisition = json.loads((run / "ACQUISITION.json").read_text())
    acquisition["expected_sha256"] = file_sha256(run / "EXPECTED.json")
    write_json(run / "ACQUISITION.json", acquisition)
    with pytest.raises(EvidenceFailure, match="result-local expected values"):
        invoke_validator(monkeypatch, contract, run, commitment)


def test_external_commitment_rejects_changed_run_selection(tmp_path, monkeypatch):
    contract, run, commitment = evidence_packet(tmp_path)
    acquisition = json.loads((run / "ACQUISITION.json").read_text())
    acquisition["histories"] = []
    write_json(run / "ACQUISITION.json", acquisition)
    with pytest.raises(EvidenceFailure, match="selection drift"):
        invoke_validator(monkeypatch, contract, run, commitment)


def test_offline_validator_requires_equal_before_after_sources(tmp_path, monkeypatch):
    contract, run, commitment = evidence_packet(tmp_path)
    after = json.loads((run / "SOURCE_AFTER.json").read_text())
    after[REQUIRED_COMMON[0]] = "0" * 64
    write_json(run / "SOURCE_AFTER.json", after)
    with pytest.raises(EvidenceFailure, match="source changed during"):
        invoke_validator(monkeypatch, contract, run, commitment)


def test_source_archive_remains_verifiable_without_original_checkout(tmp_path):
    checkout = tmp_path / "checkout"
    manifest = source_fixture(checkout, REQUIRED_BOTH)
    archive = tmp_path / "source.tar.gz"
    archive_source(checkout, manifest, archive)
    shutil.rmtree(checkout)
    verify_source_archive(archive, manifest, both_arms=True)


@pytest.mark.parametrize("damage", ["bytes", "missing", "duplicate", "symlink", "extra"])
def test_source_archive_rejects_member_or_content_damage(tmp_path, damage):
    checkout = tmp_path / "checkout"
    manifest = source_fixture(checkout, REQUIRED_BOTH)
    archive = tmp_path / "source.tar.gz"
    names = list(manifest)
    if damage == "missing":
        names.pop()
    elif damage == "duplicate":
        names[-1] = names[0]
    elif damage == "extra":
        names.append("unexpected.py")
    with tarfile.open(archive, "w:gz") as stream:
        for index, name in enumerate(names):
            data = ((checkout / name).read_bytes() if name in manifest else b"# extra\n")
            if damage == "bytes" and index == 0:
                data += b"# modified\n"
            member = tarfile.TarInfo(name)
            if damage == "symlink" and index == 0:
                member.type = tarfile.SYMTYPE
                member.linkname = "/outside/fixture.py"
                stream.addfile(member)
            else:
                member.size = len(data)
                stream.addfile(member, io.BytesIO(data))
    with pytest.raises(EvidenceFailure):
        verify_source_archive(archive, manifest, both_arms=True)


def test_offline_external_commitment_binds_source_archive(tmp_path, monkeypatch):
    contract, run, commitment = evidence_packet(tmp_path)
    archive = run / "SOURCE.tar.gz"
    archive.write_bytes(archive.read_bytes() + b"changed trailing bytes")
    with pytest.raises(EvidenceFailure, match="archive commitment drift"):
        invoke_validator(monkeypatch, contract, run, commitment)


@pytest.mark.parametrize("arm", ["actor", "djinn"])
@pytest.mark.parametrize("damage", [None, "missing_boundary", "changed_pid", "same_process",
                                    "cuda", "missing_origins", "hash", "foreign_path", "imports"])
def test_runtime_provenance_fails_closed(tmp_path, arm, damage):
    run = tmp_path / "run"
    run.mkdir()
    row = dict(runtime_evidence=synthetic_runtime_evidence(run, arm))
    records = row["runtime_evidence"]
    record = records["after_history"]
    path = run / record["path"]
    report = json.loads(path.read_text())
    if damage == "missing_boundary":
        records.pop("after_history")
    elif damage == "changed_pid":
        report["worker"]["pid"] = 999
    elif damage == "same_process":
        report["worker"]["pid"] = report["driver"]["pid"]
    elif damage == "cuda":
        report["worker"]["cuda_initialized"] = True
    elif damage == "missing_origins":
        report["worker"]["module_origins"] = {}
    elif damage == "imports":
        if arm == "actor":
            # A false empty imported_djinn_modules summary cannot hide the map.
            report["worker"]["module_origins"]["djinn.runtime"] = "/unit-only/djinn.py"
        else:
            report["worker"]["wrong_checkout"] = [{"module": "djinn", "path": "/wrong"}]
    write_json(path, report)
    record["sha256"] = file_sha256(path)
    if damage == "hash":
        path.write_text(path.read_text() + " ")
    elif damage == "foreign_path":
        foreign = tmp_path / "outside.json"
        shutil.copy2(path, foreign)
        record["path"] = "../outside.json"
    if damage is None:
        evidence_validator.validate_runtime_evidence(run, arm, row)
    else:
        with pytest.raises(EvidenceFailure):
            evidence_validator.validate_runtime_evidence(run, arm, row)


@pytest.mark.parametrize("damage", [None, "wrong_arm", "source", "missing_history", "negative"])
def test_pair_reducer_requires_complete_matching_validated_arms(tmp_path, monkeypatch, damage):
    names = ["H1", "H2", "H3a", "H3b_delivered", "H3b_abandoned", "H4"]
    checks = [dict(valid=True, arm=arm, source_manifest_sha256="same",
                   negative_controls=True, histories=[dict(history=name) for name in names])
              for arm in ("actor", "djinn")]
    if damage == "wrong_arm":
        checks[1]["arm"] = "actor"
    elif damage == "source":
        checks[1]["source_manifest_sha256"] = "different"
    elif damage == "missing_history":
        checks[1]["histories"].pop()
    elif damage == "negative":
        checks[1]["negative_controls"] = False
    pending = iter(checks)
    monkeypatch.setattr(evidence_reducer, "validate_run", lambda *args: next(pending))
    runs = [tmp_path / arm for arm in ("actor", "djinn")]
    for run in runs:
        run.mkdir()
        write_json(run / "RESULTS.json", [dict(status="passed", steps=[
            dict(outcome="success", request=dict(op="observe"))]) for name in names])
    args = (tmp_path / "contract", runs[0], tmp_path / "actor_commit",
            runs[1], tmp_path / "djinn_commit")
    if damage is not None:
        with pytest.raises(EvidenceFailure):
            evidence_reducer.reduce_pair(*args)
    else:
        result = evidence_reducer.reduce_pair(*args)
        assert result["decision"] == "CPU_SUBSTITUTE_COST_UNRESOLVED"
        assert result["gpu_safety_qualified"] is False
        assert result["physical_cost_parity_qualified"] is False
        assert result["arms"]["actor"]["exact_observations"] == 6


@pytest.mark.parametrize("damage", [None, "missing_identity", "missing_write",
                                    "duplicate_fault", "prewrite_fault", "no_completion"])
def test_known_failure_requires_postwrite_completed_fault_evidence(damage):
    step = dict(op="mutate", owner="B", writes=[dict(handle="v", delta=2)],
                fault="after_write", expect_error="known_uncommitted")
    history = dict(id="fault_evidence_fixture", steps=[step])
    events = [dict(name=name, t_ns=(i + 1) * 10, pid=123) for i, name in enumerate(
        ["tentative_write", "fault_injected", "completion_known"])]
    evidence = dict(fault_id="fixture-operation", events=events)
    if damage == "missing_identity":
        evidence.pop("fault_id")
    elif damage == "missing_write":
        events.pop(0)
    elif damage == "duplicate_fault":
        events.append(deepcopy(events[1]))
    elif damage == "prewrite_fault":
        events[1]["t_ns"] = 5
    elif damage == "no_completion":
        events.pop()
    result = dict(history=history["id"], status="passed", steps=[dict(
        index=1, request=step, outcome="known_uncommitted", fault_evidence=evidence)])
    if damage is None:
        validate_history(history, {}, result)
    else:
        with pytest.raises(EvidenceFailure):
            validate_history(history, {}, result)
