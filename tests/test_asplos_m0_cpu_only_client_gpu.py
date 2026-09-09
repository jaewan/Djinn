"""M0 requirement 1: the decisive CPU-only client environment.

Every other run in this repository hides CUDA with ``CUDA_VISIBLE_DEVICES=""`` on
a CUDA-enabled install, which the work-session prompt explicitly calls a weaker
smoke test rather than the oracle. This runs the client on a genuinely CPU-only
PyTorch wheel, inside a namespace where the GPU device nodes are not devices and
``nvidia-smi`` cannot execute.

Skipped unless a CPU-only interpreter is available, because it needs a second
environment that cannot be created from inside the test run. Build one with:

    python3 -m venv <venv>
    <venv>/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
    <venv>/bin/pip install numpy==1.26.4 transformers==4.40.2 pyyaml tqdm

then point ``DJINN_CPU_CLIENT_PYTHON`` at ``<venv>/bin/python``. Pinning the same
torch/transformers versions as the worker keeps the comparison about the build,
not the version.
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
WRAPPER = REPO_ROOT / "scripts" / "asplos_cpu_only_client.sh"

pytestmark = pytest.mark.gpu

DEFAULT_CPU_PYTHON = "/var/local/jhong/djinn-cpu-client-venv/bin/python"


def _cpu_only_python():
    """Return an interpreter whose torch has no CUDA, or None."""
    candidate = os.environ.get("DJINN_CPU_CLIENT_PYTHON", DEFAULT_CPU_PYTHON)
    if not candidate or not Path(candidate).exists():
        return None
    probe = subprocess.run(
        [candidate, "-c", "import torch; print(torch.version.cuda)"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "None":
        return None
    return candidate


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


def test_cpu_only_wheel_client_with_no_reachable_gpu(tmp_path):
    """A client with no CUDA wheel and no usable GPU still executes remotely."""
    if not torch.cuda.is_available():
        pytest.skip("the worker side still requires CUDA")
    cpu_python = _cpu_only_python()
    if cpu_python is None:
        pytest.skip("no CPU-only-wheel interpreter; see this module's docstring")
    if shutil.which("unshare") is None:
        pytest.skip("unshare is unavailable, so GPU access cannot be denied")
    cache_root = _cache_root_for("distilgpt2")
    if cache_root is None:
        pytest.skip("distilgpt2 is not cached; the harness never downloads")

    env = os.environ.copy()
    env["DJINN_CPU_CLIENT_PYTHON"] = cpu_python
    env["HF_HUB_CACHE"] = str(cache_root)
    env["HF_HOME"] = str(cache_root.parent)
    env["TRANSFORMERS_CACHE"] = str(cache_root)

    report_dir = tmp_path / "m0_cpu_only"
    completed = subprocess.run(
        [
            sys.executable,
            str(HARNESS),
            "--server-cuda",
            os.environ.get("ASPLOS_SERVER_CUDA", "0"),
            "--client-python",
            str(WRAPPER),
            "--report",
            str(report_dir),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        env=env,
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
    assert completed.returncode == 0, summary

    # The environment, proven rather than configured.
    assert client.get("client_torch_version_cuda") is None, client
    assert client.get("client_torch_version", "").endswith("+cpu"), client
    assert client.get("client_cuda_available") is False, client
    assert client.get("client_torch_cuda_devices") == 0, client
    # Device nodes are masked and nvidia-smi cannot run.
    assert client.get("client_dev_nvidia0_is_chardev") is False, client
    assert client.get("client_nvidia_smi_returncode") != 0, client

    # And the north-star path still works from there.
    assert client.get("init_status") == "success", client
    assert client.get("is_ghost") is True, client
    assert client.get("ordinary_logits_access") == "ok", client
    assert client.get("materialize_correct") is True, client
    assert client.get("server_imports") == [], client
    assert correctness.get("top5_remote") == correctness.get("top5_local"), correctness
    assert correctness.get("allclose_fp16_tolerance") is True, correctness

    shutil.rmtree(report_dir, ignore_errors=True)
