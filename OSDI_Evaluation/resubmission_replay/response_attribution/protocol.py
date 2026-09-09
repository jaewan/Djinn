"""Prospective CPU-only full-response component diagnostic; not model timing."""
from pathlib import Path
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import support
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.protocol import digest, fingerprint

SCHEMA = "r9ah-components/1"
SHAPE = [1, 2048, 32000]
PAYLOAD_BYTES = 262144000
ROUNDS = ["warmup", "observed"]
SCOPE = "CPU component roundtrip; no socket/GPU/model execution"


def make_spec(capture):
    capture = Path(capture).resolve(strict=True)
    report = support.read_json(capture / "report.json")
    episodes = [e for e in report["episodes"] if e["cut_count"] == 39 and not e["warmup"]]
    if len(episodes) != 1 or report["arm"] != "djinn" or report["spec"]["mode"] != "pilot":
        raise ValueError("one original actual Djinn cut39 pilot case required")
    episode = episodes[0]
    output = episode["outputs"]["identity"]
    value = {"schema": SCHEMA, "input": {
        "capture": str(capture), "manifest_sha256": digest(capture / "manifest.json"),
        "report_sha256": digest(capture / "report.json"), "tensor_file": output["tensor_file"],
        "tensor_sha256": output["sha256"], "shape": output["shape"], "dtype": output["dtype"],
        "payload_bytes": output["bytes"], "owner": episode["owner"], "stage": "identity",
        "metrics": output["metrics"]}, "rounds": list(ROUNDS),
        "host_limit_bytes": 4 * 1024**3, "scope": SCOPE}
    return validate(value)


def validate(spec):
    if set(spec) != {"schema", "input", "rounds", "host_limit_bytes", "scope"}:
        raise ValueError("component specification fields differ")
    if (spec["schema"] != SCHEMA or spec["scope"] != SCOPE or spec["rounds"] != ROUNDS
            or type(spec["host_limit_bytes"]) is not int or spec["host_limit_bytes"] != 4 * 1024**3):
        raise ValueError("bounded component scope differs")
    row = spec["input"]
    if set(row) != {"capture", "manifest_sha256", "report_sha256", "tensor_file", "tensor_sha256",
                    "shape", "dtype", "payload_bytes", "owner", "stage", "metrics"}:
        raise ValueError("input binding incomplete")
    if (row["shape"] != SHAPE or row["dtype"] != "torch.float32" or row["payload_bytes"] != PAYLOAD_BYTES
            or row["owner"] != "r9ag-pilot-case-cut-39" or row["stage"] != "identity"
            or not Path(row["capture"]).is_absolute() or Path(row["tensor_file"]).name != row["tensor_file"]):
        raise ValueError("selected full-size input differs")
    for key in ("manifest_sha256", "report_sha256", "tensor_sha256"):
        text = row[key]
        if type(text) is not str or len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
            raise ValueError("input digest missing")
    return spec
