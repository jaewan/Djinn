"""Acquisition-bound validation and source custody; no Djinn imports."""
import os
import json
from pathlib import Path
import secrets
import sys
import tempfile
from . import protocol
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import support as af

read_json, fingerprint = af.read_json, protocol.fingerprint
REPO = af.REPO


def write_json(path, value):
    """Publish complete evidence atomically, preserving exclusive-create semantics."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent,
                                         prefix='.' + path.name + '.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        # Same-directory hard link makes the complete file visible at once and
        # refuses an existing artifact. Readiness readers never see partial JSON.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def file_identity(path):
    path = Path(path).resolve(strict=True)
    row = path.stat()
    return {"path":str(path), "device":row.st_dev, "inode":row.st_ino, "size":row.st_size,
        "mtime_ns":row.st_mtime_ns, "ctime_ns":row.st_ctime_ns}


def identities(spec):
    base = spec["base_scope"]
    root = Path(base["model"]["snapshot"])
    return {name:file_identity(root/name) for name in base["checkpoint_manifest"]}


def full_checkpoint_check(spec):
    protocol.validate(spec)
    base = spec["base_scope"]
    before = identities(spec)
    actual = protocol.af.checkpoint_inventory(base["model"]["snapshot"])
    if actual != base["checkpoint_manifest"] or identities(spec) != before:
        raise ValueError("checkpoint payload changed during full acquisition validation")
    af.validate_config(base)
    return before


def issue_receipt(spec, out):
    observed = full_checkpoint_check(spec)
    row = {"schema":"r9ag-acquisition-validation/1", "scope_sha256":fingerprint(spec),
        "capture":str(Path(out).resolve()), "nonce":secrets.token_hex(32),
        "parent_pid":os.getpid(), "checkpoint_manifest_sha256":fingerprint(spec["base_scope"]["checkpoint_manifest"]),
        "files":observed}
    path = Path(out)/"validation_receipt.json"
    write_json(path,row)
    return path, row


def validate_child(spec, receipt_path):
    protocol.validate(spec)
    path = Path(receipt_path).resolve(strict=True)
    row = read_json(path)
    if (row.get("schema") != "r9ag-acquisition-validation/1" or row.get("scope_sha256") != fingerprint(spec)
        or row.get("capture") != str(path.parent) or len(row.get("nonce", "")) != 64
        or row.get("checkpoint_manifest_sha256") != fingerprint(spec["base_scope"]["checkpoint_manifest"])):
        raise ValueError("receipt scope/capture binding differs")
    if (os.environ.get("R9AG_RECEIPT_SHA256") != fingerprint(row)
        or os.environ.get("R9AG_RECEIPT_PATH") != str(path)):
        raise ValueError("child must inherit exact acquisition-bound receipt")
    if identities(spec) != row["files"]:
        raise ValueError("checkpoint file identity changed after full validation")
    af.validate_config(spec["base_scope"])
    return row


def load_model(spec, receipt_path, device="cuda:0"):
    validate_child(spec,receipt_path)
    import torch
    import transformers
    if torch.__version__ != "2.8.0+cu128" or transformers.__version__ != "4.44.2":
        raise ValueError("pinned software required")
    if any(k == "djinn" or k.startswith("djinn.") for k in sys.modules):
        raise RuntimeError("independent loader inherited Djinn")
    torch.set_num_threads(1)
    base = spec["base_scope"]
    target = torch.device(device)
    if target.type == "cuda":
        free, _ = torch.cuda.mem_get_info(target)
        if free < base["resources"]["device_limit_bytes"] + base["resources"]["device_headroom_bytes"]:
            raise RuntimeError("insufficient declared GPU headroom")
    elif target.type != "cpu": raise ValueError("unsupported device")
    model = transformers.AutoModelForCausalLM.from_pretrained(base["model"]["snapshot"],
        local_files_only=True, torch_dtype=torch.float16, attn_implementation="eager", low_cpu_mem_usage=True).eval()
    if base["profile"] == "actual13b" and model.config._commit_hash != base["model"]["revision"]:
        raise ValueError("loaded revision differs")
    if any(p.dtype != torch.float16 for p in model.parameters()): raise ValueError("parameter precision differs")
    validate_child(spec,receipt_path)
    return model.to(target)


def resource_row():
    row = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, text = line.partition(":")
        if key in {"VmRSS", "VmHWM", "VmLck"}:
            number, unit = text.split()
            if unit != "kB": raise ValueError("unexpected process memory unit")
            row[{"VmRSS":"rss_bytes", "VmHWM":"peak_rss_bytes", "VmLck":"vm_lck_bytes"}[key]] = int(number)*1024
    row["max_rss_bytes"] = row["peak_rss_bytes"]
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        free,total = torch.cuda.mem_get_info()
        row.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),cuda_reserved_bytes=torch.cuda.memory_reserved(),
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            driver_free_bytes=free,driver_total_bytes=total)
    row["cuda_initialized"] = bool(torch is not None and torch.cuda.is_initialized())
    return row


def check_resources(spec,row,client=False):
    limits = spec["base_scope"]["resources"]
    cap = limits["client_host_limit_bytes" if client else "worker_host_limit_bytes"]
    if not 0 < row["rss_bytes"] <= row["peak_rss_bytes"] <= cap:
        raise RuntimeError("process RSS/HWM cap exceeded")
    if client and row.get("cuda_initialized"): raise RuntimeError("client initialized CUDA")
    if not client and "cuda_allocated_bytes" in row:
        if (not 0 <= row["cuda_allocated_bytes"] <= row["cuda_reserved_bytes"] <= row["cuda_peak_reserved_bytes"] <= limits["device_limit_bytes"]
            or not row["cuda_allocated_bytes"] <= row["cuda_peak_allocated_bytes"] <= row["cuda_peak_reserved_bytes"]
            or row["driver_free_bytes"] < limits["device_headroom_bytes"]):
            raise RuntimeError("worker GPU cap/headroom failed")
    return row


def owner_name(spec,cut,phase="case"):
    if cut not in protocol.CUTS or phase not in {"case","warmup","control"}: raise ValueError("owner scope differs")
    return f"r9ag-{spec['mode']}-{phase}-cut-{cut:02d}"


def snapshot(out,extra=()):
    import torch
    here = Path(__file__).parent
    return af.snapshot(out,extra=[*here.glob("*.py"),*here.glob("*.md"),
        Path(torch.__file__).parent/"utils/_contextlib.py",*extra])


source_boundary = af.source_boundary
