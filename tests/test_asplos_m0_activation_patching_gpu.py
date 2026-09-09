"""M0 requirement 4 against the production worker on a real GPU.

Drives ``scripts/asplos_m0_activation_patching.py``, which captures a real
model's residual stream on the worker and substitutes it into a later forward
pass.  The unit-level mechanism is covered on CPU by
``test_asplos_m0_activation_hooks.py``; this is the end-to-end oracle, including
agreement with a fully resident local reference.

Requires an idle GPU and the resource locks. The caller supplies both; see the
harness docstring for the flock invocation.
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
HARNESS = REPO_ROOT / "scripts" / "asplos_m0_activation_patching.py"

pytestmark = pytest.mark.gpu


def _cache_root_for(model_id: str):
    roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    folder = "models--" + model_id.replace("/", "--")
    for root in roots:
        if root and (Path(root) / folder / "snapshots").is_dir():
            return Path(root)
    return None


def test_activation_patching_matches_a_resident_reference(tmp_path):
    """Capture on the worker, patch a later pass, and agree with plain PyTorch."""
    if not torch.cuda.is_available():
        pytest.skip("the worker requires CUDA")
    if _cache_root_for("distilgpt2") is None:
        pytest.skip("distilgpt2 is not cached; the harness never downloads")

    report_dir = tmp_path / "m0_activation_patching"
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
        f"harness produced no summary\nstdout:\n{completed.stdout[-3000:]}"
        f"\nstderr:\n{completed.stderr[-3000:]}"
    )
    summary = json.loads(summary_path.read_text())
    client = summary.get("client") or {}
    correctness = summary.get("correctness") or {}
    exactness = summary.get("exactness") or {}
    effect = summary.get("effect") or {}
    assert completed.returncode == 0, summary

    # The client boundary and the ghost hold.
    assert client.get("init_status") == "success", client
    assert client.get("is_ghost") is True, client
    assert client.get("client_torch_cuda_devices") == 0, client
    assert client.get("server_imports") == [], client

    # The capture happened on the worker, and the client learned its shape from
    # the worker rather than assuming it.
    capture_report = client.get("capture_report") or {}
    assert client.get("capture_completed") is True, client
    assert capture_report.get("nbytes", 0) > 0, capture_report
    assert client.get("handle_shape") == capture_report.get("shape"), client
    # Only the logits came back; the activation's bytes never left the worker.
    assert client.get("capture_response_logits_shape")[:2] == capture_report["shape"][:2]

    # Oracle 1: identity substitution is exact, so the mechanism itself is exact.
    assert exactness.get("capture_pass_max_abs_err") == 0.0, exactness
    assert exactness.get("identity_patch_within_noise_floor") is True, exactness

    # Oracle 2: agreement with the fully resident reference, and a real effect.
    assert correctness.get("shape_match") is True, correctness
    assert correctness.get("patched_allclose_fp16_tolerance") is True, correctness
    assert correctness.get("patched_top5_remote") == correctness.get(
        "patched_top5_local"
    ), correctness
    # The unpatched control must agree at the same tolerance, otherwise agreement
    # on the patched run would say nothing about the patch.
    assert correctness.get("corrupt_allclose_fp16_tolerance") is True, correctness
    assert effect.get("patched_vs_corrupt_max_abs_err", 0) > 0.01, effect
    assert effect.get("patched_vs_clean_max_abs_err", 0) > 0.01, effect

    # Oracle 3: worker-enforced isolation, and no state left behind.
    assert str(client.get("cross_session_patch", "")).startswith("refused"), client
    assert client.get("handle_closed") is True, client

    shutil.rmtree(report_dir, ignore_errors=True)
