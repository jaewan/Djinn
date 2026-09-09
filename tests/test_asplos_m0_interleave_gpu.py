"""Two independently owned clients on one real worker (requires a GPU).

Everything else in the M0 evidence is single-client, and the earlier
multi-tenant oracles ran both "tenants" in one process. This drives the
production `DjinnServer` from two separate client processes.

It proves concurrency and isolation. It does NOT prove the M0 parking
requirement -- nothing parks yet, so "while one session is parked another makes
progress" remains unproven; see the harness docstring.

As with the other real-worker test, the caller owns the resource locks.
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
HARNESS = REPO_ROOT / "scripts" / "asplos_m0_two_client_interleave.py"

pytestmark = pytest.mark.gpu


def test_two_clients_interleave_without_observing_each_other(tmp_path):
    """Both tenants progress, overlap in time, and stay isolated."""
    if not torch.cuda.is_available():
        pytest.skip("the worker's registration/state path requires CUDA")

    report_dir = tmp_path / "m0_interleave"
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
        timeout=1800,
        cwd=str(REPO_ROOT),
    )
    print(completed.stdout[-4000:])

    summary_path = report_dir / "summary.json"
    assert summary_path.exists(), (
        "harness produced no summary\n"
        f"stdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-4000:]}"
    )
    summary = json.loads(summary_path.read_text())
    assert completed.returncode == 0, summary

    reports = summary["reports"]
    assert set(reports) == {"a", "b"}, sorted(reports)

    for label, report in reports.items():
        # Each tenant's arithmetic is its own; cross-talk would corrupt it.
        assert report["final_value"] == report["expected_final"], (label, report)
        assert report["peer_found"] is True, label
        assert report["server_imports"] == [], (label, report["server_imports"])

    # Isolation: every attempt used a valid peer state id under the caller's own
    # session, so it reached the worker rather than being refused client-side.
    isolation = summary["isolation"]
    assert isolation["cross_read_attempts"] >= 2 * summary["rounds"], isolation
    assert isolation["cross_reads_served"] == [], isolation

    # Concurrency: sequential execution would satisfy everything above.
    interleaving = summary["interleaving"]
    assert interleaving["overlap_seconds"] > 0, interleaving
    assert interleaving["b_events_inside_a"] > 0, interleaving
    assert interleaving["a_events_inside_b"] > 0, interleaving

    shutil.rmtree(report_dir, ignore_errors=True)
