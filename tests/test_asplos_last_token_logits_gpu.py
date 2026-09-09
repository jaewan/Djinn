"""The last-token-logits contract against the production worker.

Drives ``scripts/asplos_last_token_logits.py``. The unit-level contract is in
``tests/test_asplos_response_contract.py``; this is the end-to-end oracle, and the
one that establishes the reduction is lossless on a real model.

Requires an idle GPU and the resource locks; see the harness docstring.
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
HARNESS = REPO_ROOT / "scripts" / "asplos_last_token_logits.py"

pytestmark = pytest.mark.gpu


def _cached(model_id: str) -> bool:
    roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    folder = "models--" + model_id.replace("/", "--")
    return any(root and (Path(root) / folder / "snapshots").is_dir() for root in roots)


def test_last_token_logits_is_lossless_and_faster(tmp_path):
    """The reduction must keep the retained row exactly, and actually pay off."""
    if not torch.cuda.is_available():
        pytest.skip("the worker requires CUDA")
    if not _cached("distilgpt2"):
        pytest.skip("distilgpt2 is not cached; the harness never downloads")

    report_dir = tmp_path / "last_token_logits"
    completed = subprocess.run(
        [
            sys.executable,
            str(HARNESS),
            "--server-cuda",
            os.environ.get("ASPLOS_SERVER_CUDA", "0"),
            # Shorter than the recorded measurement run: this checks the contract,
            # not the headline number, and a test should not hold a GPU for long.
            "--lengths",
            "8,128",
            "--repeats",
            "3",
            "--report",
            str(report_dir),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        cwd=str(REPO_ROOT),
    )
    print(completed.stdout[-3000:])

    summary_path = report_dir / "summary.json"
    assert summary_path.exists(), (
        f"harness produced no summary\nstdout:\n{completed.stdout[-2000:]}"
        f"\nstderr:\n{completed.stderr[-2000:]}"
    )
    summary = json.loads(summary_path.read_text())
    client = summary.get("client") or {}
    arms = client.get("arms") or {}
    assert completed.returncode == 0, summary

    assert client.get("client_torch_cuda_devices") == 0, client
    assert client.get("server_imports") == [], client

    for length, row in arms.items():
        # Losslessness first: a latency win from a different answer is worthless.
        assert row["last_row_bit_identical"] is True, (length, row)
        assert row["last_row_max_abs_err"] == 0.0, (length, row)
        # The sequence dimension is kept, so logits[:, -1, :] is unchanged.
        assert row["last_token"]["logits_shape"][1] == 1, (length, row)
        assert row["payload_reduction_factor"] > 1.0, (length, row)

    # Opt-in and scoped, not latched: a sticky reduction would silently shorten
    # every later response and invalidate the full-sequence oracles.
    assert client.get("full_sequence_restored_after_context") is True, client
    assert client.get("shape_after_context")[1] == 64, client

    # At 128 tokens the response already dominates, so the win must be visible
    # rather than lost in noise. Deliberately loose: this asserts the mechanism
    # pays off, not a specific headline number.
    if "128" in arms:
        assert arms["128"]["speedup"] > 1.5, arms["128"]

    shutil.rmtree(report_dir, ignore_errors=True)
