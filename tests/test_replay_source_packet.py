import importlib.util
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location("source_packet", Path(__file__).parents[1] / "scripts/replay_source_packet.py")
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)


@pytest.mark.parametrize("name", [".api.json", ".env", ".claude/settings.json", "OSDI_Paper/main.tex",
    "artifacts/run/report.json", "OSDI_Evaluation/x/executed_source/a.py", "OSDI_Evaluation/x/capture_v1/report.json",
    "OSDI_Evaluation/x/preparation_v1/source.py", "../escape.py", "/tmp/absolute.py", "tests/key.pem",
    ".env.sha256", "docs/.api.sha256", "artifacts/run/source.sha256",
    "OSDI_Evaluation/resubmission_replay/idle_tenancy/tenancy.jsonl"])
def test_excludes_private_and_generated_files(name):
    assert not packet.selected(name)


@pytest.mark.parametrize("name", ["djinn/server/continuation_executor.py", "tests/test_generation_workspace.py",
    "OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/run.py", "requirements/replay-py311-cu128.txt", "REPRODUCING.md",
    "state_census/audit/inventory.py", "Evaluation/common/djinn_init.py"])
def test_includes_source(name):
    assert packet.selected(name)


def fixture(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "README.md").write_text("source\n")
    # Exclusion must occur before reading a credential file.
    (root / ".api.json").write_text("not a source file")
    def fake_git(_root, *args):
        return b"README.md\0.api.json\0missing.md\0" if args[0] == "ls-files" else b"a" * 40 + b"\n"
    return root, fake_git


def test_export_preserves_worktree_and_verifies_copy(tmp_path):
    root, fake_git = fixture(tmp_path)
    out = tmp_path / "preview"
    with patch.object(packet, "git", side_effect=fake_git):
        result = packet.export(root, out)
    assert result["verified"] and result["github_published"] is False
    assert (root / ".api.json").is_file() and not (out / ".api.json").exists()
    assert json.loads((out / packet.MANIFEST).read_text())["inspection"]["tracked_deletions_preserved"] == ["missing.md"]
    (out / "README.md").write_text("wrong")
    with pytest.raises(ValueError, match="differs"):
        packet.verify(out)


def test_export_preserves_and_verifies_contract_hash_sidecar(tmp_path):
    root, _ = fixture(tmp_path)
    name = "docs/asplos/tensor_process_contract_v0.sha256"
    source = root / name
    source.parent.mkdir(parents=True)
    source.write_text("a" * 64 + "  tensor_process_contract_v0.json\n")

    def fake_git(_root, *args):
        return name.encode() + b"\0" if args[0] == "ls-files" else b"b" * 40 + b"\n"

    out = tmp_path / "preview"
    with patch.object(packet, "git", side_effect=fake_git):
        assert packet.export(root, out)["verified"]
    assert (out / name).read_bytes() == source.read_bytes()
    manifest = json.loads((out / packet.MANIFEST).read_text())
    assert name in {row["path"] for row in manifest["files"]}
    (out / name).write_text("c" * 64 + "  tensor_process_contract_v0.json\n")
    with pytest.raises(ValueError, match="differs"):
        packet.verify(out)


def test_smoke_checks_current_selected_route_and_qualification_entrypoints(tmp_path):
    with patch.object(packet.subprocess, "run") as run:
        packet._smoke_imports(tmp_path)
    command = run.call_args.args[0]
    names = json.loads(command[-1])
    assert len(names) == len(set(names))
    assert {
        "djinn.server.server_main",
        "djinn.frontend.core.remote_tensor_rpc",
        "djinn.frontend.core.remote_tensor_plan",
        "djinn.server.remote_tensor_runtime",
        "djinn.server.remote_tensor_groups",
        "djinn.server.remote_region_executor",
        "OSDI_Evaluation.transformer_full.qualify",
        "OSDI_Evaluation.transformer_full.audit_qualification",
        "OSDI_Evaluation.resubmission_replay.original_roster.service",
    } <= set(names)
    assert "-I" in command
    assert run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert "PYTHONPATH" not in run.call_args.kwargs["env"]


def test_refuses_existing_or_in_worktree_destination(tmp_path):
    root, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="new output"):
        packet.export(root, root / "copy")
    with pytest.raises(ValueError, match="new output"):
        packet.export(root, root)


def test_secret_detection_never_returns_matching_bytes(tmp_path):
    root, fake_git = fixture(tmp_path)
    secret = "hf_" + "Q" * 32
    (root / "README.md").write_text(secret)
    with patch.object(packet, "git", side_effect=fake_git):
        _, result = packet.inspect(root)
        assert result["suspected_secret_files"] == [{"path": "README.md", "pattern": 0}]
        assert secret not in json.dumps(result)
        with pytest.raises(ValueError, match="suspected secrets"):
            packet.export(root, tmp_path / "preview")


def test_refuses_symlink_source(tmp_path):
    root, fake_git = fixture(tmp_path)
    (root / "README.md").unlink()
    (root / "README.md").symlink_to(root / ".api.json")
    with patch.object(packet, "git", side_effect=fake_git), pytest.raises(ValueError, match="nonregular"):
        packet.inspect(root)


def committed_fixture(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "README.md").write_text("committed source\n")
    packet.git(root, "add", "README.md")
    packet.git(root, "-c", "user.name=Source Packet Test", "-c", "user.email=test@example.invalid",
               "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
    return root


def test_checkout_smoke_requires_real_clean_git_tree(tmp_path):
    root = committed_fixture(tmp_path)
    with patch.object(packet, "_smoke_imports") as imports:
        result = packet.smoke_checkout(root)
    imports.assert_called_once_with(root)
    assert result["clean"] and result["tracked_files"] == 1
    assert result["commit"] == packet.git(root, "rev-parse", "HEAD").decode().strip()
    assert result["remote_availability_verified"] is False


@pytest.mark.parametrize("name", ["README.md", "untracked.md"])
def test_checkout_smoke_refuses_dirty_or_untracked_source_before_import(tmp_path, name):
    root = committed_fixture(tmp_path)
    (root / name).write_text("changed\n")
    with patch.object(packet, "_smoke_imports") as imports, pytest.raises(ValueError, match="changes"):
        packet.smoke_checkout(root)
    imports.assert_not_called()


def test_checkout_smoke_rechecks_source_after_import(tmp_path):
    root = committed_fixture(tmp_path)
    def mutate(_root):
        (root / "README.md").write_text("mutation during imports\n")
    with patch.object(packet, "_smoke_imports", side_effect=mutate), pytest.raises(ValueError, match="changes"):
        packet.smoke_checkout(root)


def test_checkout_smoke_refuses_subdirectory(tmp_path):
    root = committed_fixture(tmp_path)
    nested = root / "nested"
    nested.mkdir()
    with pytest.raises(ValueError, match="checkout root"):
        packet.checkout_identity(nested)
