"""Job 5 CLIP compatibility slice: local reference plus Djinn fail-closed edge."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


REFERENCE_CODE = r'''
import hashlib, json, os, time
import torch
from transformers import CLIPModel

started = time.perf_counter()
torch.manual_seed(0)
model = CLIPModel.from_pretrained(
    os.environ["JOB5_MODEL_ID"],
    revision=os.environ["JOB5_MODEL_REVISION"],
    torch_dtype=torch.float32,
    local_files_only=True,
).eval().cuda()

input_ids = torch.zeros((2, 77), dtype=torch.long, device="cuda")
input_ids[:, 0] = 49406
input_ids[0, 1:5] = torch.tensor([320, 1125, 539, 2368], device="cuda")
input_ids[1, 1:5] = torch.tensor([320, 1929, 539, 2368], device="cuda")
input_ids[:, 5] = 49407
attention_mask = torch.zeros_like(input_ids)
attention_mask[:, :6] = 1
pixel_values = torch.linspace(
    -1.0, 1.0, 3 * 224 * 224, dtype=torch.float32, device="cuda"
).reshape(1, 3, 224, 224)

with torch.no_grad():
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        return_dict=True,
    )

logits = output.logits_per_image.float().cpu().contiguous()
report = {
    "model_class": type(model).__name__,
    "cuda_devices": torch.cuda.device_count(),
    "logits_shape": list(logits.shape),
    "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
    "ranking": logits.argsort(dim=-1, descending=True).tolist(),
    "text_embeds_shape": list(output.text_embeds.shape),
    "image_embeds_shape": list(output.image_embeds.shape),
    "finite": bool(torch.isfinite(logits).all()),
    "wall_seconds": time.perf_counter() - started,
}
print("REFERENCE_REPORT=" + json.dumps(report), flush=True)
'''


CLIENT_CODE = r'''
import json, os, sys, time
from importlib.abc import MetaPathFinder

class Sentinel(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            raise ModuleNotFoundError("client boundary forbids " + fullname, name=fullname)
        return None

sys.meta_path.insert(0, Sentinel())
started = time.perf_counter()
import torch, transformers, djinn

init_result = djinn.init(auto_connect=False, intercept_huggingface=True)
error = None
try:
    transformers.AutoModel.from_pretrained(
        os.environ["JOB5_MODEL_ID"],
        revision=os.environ["JOB5_MODEL_REVISION"],
    )
    outcome = "SERVED"
except BaseException as exc:
    outcome = "refused"
    error = {"type": type(exc).__name__, "message": str(exc)}

print("CLIENT_REPORT=" + json.dumps({
    "init_status": init_result.get("status"),
    "cuda_devices": torch.cuda.device_count(),
    "torch_version_cuda": torch.version.cuda,
    "outcome": outcome,
    "error": error,
    "wall_seconds": time.perf_counter() - started,
}), flush=True)
'''


def _extract(prefix: str, text: str):
    for line in text.splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--report", default=None)
    parser.add_argument("--client-python", default=None)
    args = parser.parse_args()

    recorded_root = os.environ.get("DJINN_RECORDED_ARTIFACT_DIR")
    report_dir = (
        Path(args.report)
        if args.report
        else Path(recorded_root) / "application"
        if recorded_root
        else REPO_ROOT / "artifacts/asplos/job5_clip_scratch"
    )
    report_dir.mkdir(parents=True, exist_ok=False)
    client_python = args.client_python or sys.executable

    snapshot = (
        Path.home() / ".cache/huggingface/hub"
        / f"models--{args.model_id.replace('/', '--')}"
        / "snapshots" / args.model_revision
    )
    base = os.environ.copy()
    base.update({
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "JOB5_MODEL_ID": args.model_id,
        "JOB5_MODEL_REVISION": args.model_revision,
    })
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        base[name] = "1"

    started = time.perf_counter()
    reference_env = dict(base)
    reference_env["CUDA_VISIBLE_DEVICES"] = args.server_cuda
    reference = subprocess.run(
        [sys.executable, "-c", REFERENCE_CODE],
        capture_output=True, text=True, timeout=120, env=reference_env,
        cwd=str(REPO_ROOT),
    )
    (report_dir / "reference.stdout.log").write_text(reference.stdout)
    (report_dir / "reference.stderr.log").write_text(reference.stderr)

    client_env = dict(base)
    client_env["CUDA_VISIBLE_DEVICES"] = ""
    client = subprocess.run(
        [client_python, "-c", CLIENT_CODE],
        capture_output=True, text=True, timeout=120, env=client_env,
        cwd=str(REPO_ROOT),
    )
    (report_dir / "client.stdout.log").write_text(client.stdout)
    (report_dir / "client.stderr.log").write_text(client.stderr)

    local = _extract("REFERENCE_REPORT=", reference.stdout)
    remote = _extract("CLIENT_REPORT=", client.stdout)
    total = time.perf_counter() - started
    expected_fragment = "remote semantics are not yet supported"
    passed = bool(
        snapshot.is_dir()
        and reference.returncode == 0 and local and local.get("finite")
        and local.get("logits_shape") == [1, 2]
        and client.returncode == 0 and remote
        and remote.get("cuda_devices") == 0
        and remote.get("torch_version_cuda") is None
        and remote.get("outcome") == "refused"
        and expected_fragment in (remote.get("error") or {}).get("message", "")
        and total < 120.0
    )
    summary = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "snapshot": str(snapshot),
        "local_pytorch": local,
        "djinn": remote,
        "reference_returncode": reference.returncode,
        "client_returncode": client.returncode,
        "unsupported_operations": [
            "intercepted AutoModel class selection",
            "CLIP multi-field structured output",
        ],
        "practical_alternative": "local PyTorch or a dedicated embedding service",
        "absolute_slo_seconds": 120.0,
        "wall_seconds": total,
        "application_pass": passed,
        "pass_semantics": "local reference reproducible and Djinn fails closed",
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
