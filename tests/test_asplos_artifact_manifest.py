import hashlib

import pytest

from scripts.asplos_experiment import verify_artifact_manifest


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_manifest_verifier_rejects_unlisted_files(tmp_path):
    payload = b"evidence\n"
    (tmp_path / "evidence.txt").write_bytes(payload)
    (tmp_path / "manifest.sha256").write_text(
        f"{_digest(payload)}  evidence.txt\n"
    )
    assert verify_artifact_manifest(tmp_path)["ok"] is True

    (tmp_path / "unlisted.txt").write_text("mutation")
    with pytest.raises(ValueError, match="extras"):
        verify_artifact_manifest(tmp_path)


def test_manifest_verifier_rejects_hash_mismatch(tmp_path):
    (tmp_path / "evidence.txt").write_text("changed")
    (tmp_path / "manifest.sha256").write_text(
        f"{_digest(b'original')}  evidence.txt\n"
    )
    with pytest.raises(ValueError, match="mismatched"):
        verify_artifact_manifest(tmp_path)
