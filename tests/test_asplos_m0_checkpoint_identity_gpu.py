"""M0 requirement 8 against the production worker, with two real checkpoints.

Requirement 8 is that different model *contents* under one public model name must
not alias. ``test_asplos_m0_text_identity.py`` pins the client-side fingerprint
contract against a worker double and a fake ``transformers``; this drives the real
``DjinnServer`` with two genuine ``distilgpt2`` checkpoints that differ in one
weight tensor, published as two revisions of the same name.

This oracle originally failed, and finding that was its point. Two revisions got
distinct fingerprints and distinct registrations, but the worker served the first
checkpoint's weights to both tenants, because ``ModelCacheV23.register_model``
keyed the shared Text Segment by ``model_id`` rather than by content:

    success = self.vmu.load_model_to_text(model_id, state_dict)   # False the 2nd time
    ...
    model_data = self.vmu.text_segment.loaded_models[model_id]    # the FIRST model's
    target.data = view                                            # rebinds the 2nd

so the second registration's own ``state_dict`` was discarded and its parameters
rebound to the first model's views. Measured then: B matched A's resident
reference (0.077) instead of its own (1.805), and the two served results were
bit-identical. The census audit had flagged exactly this -- decision point
``model_text_registration`` says "audit model-id/content keys" -- and its probe had
recorded the aliasing as fact.

Weight storage is now content-addressed, so each tenant receives its own
checkpoint and neither receives the other's. The assertions below are live. The
unit-level contract, including the sharing this must not break, is in
``tests/test_asplos_m0_text_segment_aliasing.py``.

Requires an idle GPU and the resource locks; see the harness docstring. On a busy
host the VMU sizes its slab from ``torch.cuda.memory_reserved`` rather than
``mem_get_info``, so it ignores other processes' memory and will try to allocate
far more than is free; ``GENIE_VMU_OS_RESERVE_GB`` bounds it for a correctness run.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS = REPO_ROOT / "scripts" / "asplos_m0_checkpoint_identity.py"

pytestmark = pytest.mark.gpu


def _cached(model_id: str) -> bool:
    roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    folder = "models--" + model_id.replace("/", "--")
    return any(
        root and (Path(root) / folder / "snapshots").is_dir() for root in roots
    )


@pytest.fixture(scope="module")
def identity_run(tmp_path_factory):
    """Run the harness once; both oracles read the same artifact.

    It builds ~700 MB of scratch checkpoints and boots a worker, so running it
    per-test would be wasteful.
    """
    if not torch.cuda.is_available():
        pytest.skip("the worker requires CUDA")
    if not _cached("distilgpt2"):
        pytest.skip("distilgpt2 is not cached; the harness never downloads")

    report_dir = tmp_path_factory.mktemp("m0_checkpoint_identity") / "run"
    completed = subprocess.run(
        [
            sys.executable,
            str(HARNESS),
            "--server-cuda",
            os.environ.get("ASPLOS_SERVER_CUDA", "0"),
            "--report",
            str(report_dir),
        ],
        capture_output=True,
        text=True,
        timeout=3600,
        cwd=str(REPO_ROOT),
    )
    summary_path = report_dir / "summary.json"
    assert summary_path.exists(), (
        f"harness produced no summary\nstdout:\n{completed.stdout[-3000:]}"
        f"\nstderr:\n{completed.stderr[-3000:]}"
    )
    summary = json.loads(summary_path.read_text())
    summary["_returncode"] = completed.returncode
    yield summary
    shutil.rmtree(report_dir, ignore_errors=True)


def test_the_two_checkpoints_genuinely_differ(identity_run):
    """Without this, every other assertion here would pass vacuously."""
    reference = identity_run.get("reference") or {}
    assert reference.get("local_a_vs_b_max_abs_err", 0) > 0.1, reference


def test_two_revisions_of_one_name_get_distinct_client_identity(identity_run):
    """The client half of requirement 8, which does hold."""
    client = identity_run.get("client") or {}
    assert client.get("init_status") == "success", client
    assert client.get("is_ghost_a") is True and client.get("is_ghost_b") is True, client
    assert client.get("client_torch_cuda_devices") == 0, client
    assert client.get("server_imports") == [], client

    # Same public name, identical resolved config, different pinned revision.
    # Only the revision distinguishes them, which is the hard case: a ghost holds
    # no weights, so it cannot hash values to tell the checkpoints apart.
    assert client.get("configs_identical") is True, client
    assert client.get("fingerprints_differ") is True, client
    assert client.get("revision_a_seen") != client.get("revision_b_seen"), client


def test_each_tenant_receives_its_own_checkpoint(identity_run):
    """The worker half of requirement 8, now that weights are content-addressed."""
    client = identity_run.get("client") or {}
    correctness = identity_run.get("correctness") or {}

    assert identity_run["_returncode"] == 0, identity_run
    # The two tenants must receive different values, since their weights differ.
    assert client.get("a_vs_b_max_abs_err", 0) > 0.1, client
    # And registering B must not have displaced or overwritten A's entry.
    assert client.get("a_stable_after_b_registered_max_abs_err") == 0.0, client

    # Each matches its own checkpoint's fully resident reference...
    assert correctness.get("a_matches_own_reference") is True, correctness
    assert correctness.get("b_matches_own_reference") is True, correctness
    assert correctness.get("top5_a_remote") == correctness.get("top5_a_local"), correctness
    assert correctness.get("top5_b_remote") == correctness.get("top5_b_local"), correctness
    # ...and neither matches the other's, which is what the aliasing produced.
    assert correctness.get("a_matches_other_reference") is False, correctness
    assert correctness.get("b_matches_other_reference") is False, correctness
