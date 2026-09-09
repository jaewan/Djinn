"""M0 north-star check against the real worker (requires a GPU).

Marked ``gpu`` because the worker's model-registration path needs CUDA: the
client/worker handshake runs fine CPU-only, but registering a ghost fails with
"No CUDA GPUs are available".

This is the only test here that talks to the production ``DjinnServer`` rather
than a loopback double, so it is what keeps the doubles honest. It shells out to
``scripts/asplos_m0_real_worker.py`` so the same command is reproducible by hand
and in the artifact record.

The caller is responsible for the resource locks (see the script docstring); the
test does not take them itself, because a lock has to be held by the supervising
process for the whole tree, not acquired in a fixture and dropped.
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
HARNESS = REPO_ROOT / "scripts" / "asplos_m0_real_worker.py"

pytestmark = pytest.mark.gpu


def _cache_root_for(model_id: str):
    """Return the hub cache root holding this model, or None.

    The harness never downloads, so the test must both skip when the model is
    absent AND point the harness at the root where it actually found it.
    Checking one set of roots while the subprocess inherits a different HF_HOME
    is how this test previously failed with an empty, undiagnosable subprocess.
    """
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


def test_cpu_only_client_matches_local_reference_on_real_worker(tmp_path):
    """One djinn.init, ordinary from_pretrained, real GPU worker, right answers."""
    if not torch.cuda.is_available():
        pytest.skip("real-worker registration requires CUDA on the worker side")
    cache_root = _cache_root_for("distilgpt2")
    if cache_root is None:
        pytest.skip("distilgpt2 is not in the Hugging Face cache; harness never downloads")

    # Pin the subprocess at the root we actually found it in, so the test cannot
    # pass its own guard and then hand the harness a different, empty cache.
    env = os.environ.copy()
    env["HF_HUB_CACHE"] = str(cache_root)
    env["HF_HOME"] = str(cache_root.parent)
    env["TRANSFORMERS_CACHE"] = str(cache_root)

    report_dir = tmp_path / "m0_real_worker"
    completed = subprocess.run(
        [
            sys.executable,
            str(HARNESS),
            "--model-id",
            "distilgpt2",
            "--server-cuda",
            os.environ.get("ASPLOS_SERVER_CUDA", "0"),
            "--report",
            str(report_dir),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        cwd=str(REPO_ROOT),
        env=env,
    )

    print(completed.stdout[-4000:])
    summary_path = report_dir / "summary.json"
    assert summary_path.exists(), (
        "harness produced no summary\n"
        f"stdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-4000:]}"
    )
    summary = json.loads(summary_path.read_text())
    client = summary.get("client") or {}
    correctness = summary.get("correctness") or {}

    assert completed.returncode == 0, summary

    # The client really had no GPU and never reached into the server package.
    assert client.get("client_torch_cuda_devices") == 0, client
    assert client.get("server_imports") == [], client
    # Ordinary Hugging Face usage produced a ghost, not a local weight load.
    assert client.get("init_status") == "success", client
    assert client.get("is_ghost") is True, client
    # And the remote answer matches a fully resident local reference.
    assert correctness.get("shape_match") is True, correctness
    assert correctness.get("argmax_last_match") is True, correctness
    assert correctness.get("top5_remote") == correctness.get("top5_local"), correctness
    # fp16 worker vs fp32 reference: justified agreement, not bit-exactness.
    assert correctness.get("allclose_fp16_tolerance") is True, correctness
    # Ordinary Hugging Face access, not just positional tensor use.
    assert client.get("ordinary_logits_access") == "ok", client
    assert client.get("mapping_access_matches") is True, client
    # And a captured tensor program materializes from the worker.
    assert client.get("materialize_correct") is True, client
    assert client.get("materialize_is_lazy") is False, client

    shutil.rmtree(report_dir, ignore_errors=True)
