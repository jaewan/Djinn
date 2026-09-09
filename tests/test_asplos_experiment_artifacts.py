import hashlib
import json
from pathlib import Path

import pytest

from scripts import asplos_experiment


def _restore_writable(root: Path) -> None:
    root.chmod(0o755)
    for path in root.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


def test_artifact_run_refuses_overwrite_and_seals_hashes(monkeypatch, tmp_path):
    monkeypatch.setattr(
        asplos_experiment,
        "repository_facts",
        lambda _repo: {"head": "a" * 40, "dirty": False, "dirty_entries": []},
    )
    monkeypatch.setattr(
        asplos_experiment,
        "resource_census",
        lambda: {"utc": "2026-08-10T00:00:00+00:00"},
    )
    final = tmp_path / "run"
    run = asplos_experiment.ArtifactRun(final, tmp_path, ["experiment"])
    stage = run.begin()
    run.write_initial_provenance()
    (stage / "result.txt").write_text("evidence\n")
    published = run.finalize(0)

    try:
        assert published == final
        assert final.stat().st_mode & 0o222 == 0
        provenance = json.loads((final / "provenance.json").read_text())
        assert provenance["status"] == "passed"
        manifest = (final / "manifest.sha256").read_text().splitlines()
        assert any(line.endswith("  result.txt") for line in manifest)
        for line in manifest:
            expected, relative = line.split("  ", 1)
            assert hashlib.sha256((final / relative).read_bytes()).hexdigest() == expected

        another = asplos_experiment.ArtifactRun(final, tmp_path, ["experiment"])
        with pytest.raises(FileExistsError, match="refusing existing"):
            another.begin()
    finally:
        _restore_writable(final)
