"""Independent full-response CPU diagnostic reader; never imports its producers."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import struct


SCHEMA = "r9ah-components/1"
SCOPE = "CPU component roundtrip; no socket/GPU/model execution"
ACTUAL_SHAPE = [1, 2048, 32000]
ACTUAL_BYTES = 262144000
ROUNDS = ("warmup", "observed")
TOP_LEVEL = ("serialize_execute_response", "frame_payload_sha256", "deserialize_execute_response")
WRAPPED = (*TOP_LEVEL, "serialize_tensor", "deserialize_tensor")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def same(left, right):
    return json.dumps(left, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(
        right, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def json_value(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("nonfinite JSON value: " + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def read_json(path):
    return json_value(Path(path).read_text())


def contained(root, name):
    require(type(name) is str and name and not Path(name).is_absolute() and ".." not in Path(name).parts,
        "artifact path missing or escaping")
    path = (Path(root) / name).resolve(strict=True)
    require(path.is_relative_to(Path(root).resolve()) and path.is_file(), "artifact escaped capture")
    return path


def tensor_bytes(value, shape):
    import torch
    require(torch.is_tensor(value) and value.device.type == "cpu" and value.dtype == torch.float32
        and list(value.shape) == shape and value.is_contiguous() and bool(torch.isfinite(value).all()),
        "complete finite contiguous FP32 CPU tensor required")
    return value.numpy().tobytes()


def specification(spec, *, actual=False):
    require(type(spec) is dict and set(spec) == {"schema", "input", "rounds", "host_limit_bytes", "scope"}
        and spec["schema"] == SCHEMA and spec["scope"] == SCOPE and spec["rounds"] == list(ROUNDS)
        and same(spec["host_limit_bytes"], 4 * 1024**3), "bounded component specification differs")
    row = spec["input"]
    require(set(row) == {"capture", "manifest_sha256", "report_sha256", "tensor_file", "tensor_sha256",
        "shape", "dtype", "payload_bytes", "owner", "stage", "metrics"}, "input binding fields incomplete")
    shape = row["shape"]
    require(type(shape) is list and len(shape) == 3 and all(integer(v, 1) for v in shape)
        and shape[0] == 1 and row["dtype"] == "torch.float32"
        and same(row["payload_bytes"], math.prod(shape)*4), "input full-tensor geometry differs")
    require(Path(row["capture"]).is_absolute() and Path(row["tensor_file"]).name == row["tensor_file"]
        and row["owner"] == "r9ag-pilot-case-cut-39" and row["stage"] == "identity"
        and type(row["metrics"]) is dict and row["metrics"].get("session_id") == row["owner"],
        "selected source response owner/stage differs")
    require(all(type(row[key]) is str and HEX.fullmatch(row[key]) for key in (
        "manifest_sha256", "report_sha256", "tensor_sha256")), "selected source digest missing")
    if actual:
        require(same(shape, ACTUAL_SHAPE) and same(row["payload_bytes"], ACTUAL_BYTES),
            "sealed execution must use selected complete 250-MiB response")
    return shape


def parse_frame(frame, *, shape, metrics, expected_raw):
    """Parse only the selected binary Tensor case, independently of Djinn."""
    require(type(frame) is bytes and len(frame) >= 6 and frame[0] == 2 and frame[5] == 1,
        "binary response version or single-Tensor type differs")
    offset = 6
    def take(length):
        nonlocal offset
        require(integer(length) and offset + length <= len(frame), "binary frame truncated")
        part = frame[offset:offset+length]
        offset += length
        return part
    def length(width):
        return int.from_bytes(take(width), "big")
    metadata = json_value(take(struct.unpack(">I", frame[1:5])[0]).decode("utf-8"))
    require(type(metadata) is dict and set(metadata) == {"status", "metrics", "result_structure"}
        and metadata["status"] == "success" and metadata["result_structure"] is None
        and same(metadata["metrics"], metrics), "serialized status/metrics/result structure differs")
    actual_shape = json_value(take(length(4)).decode("utf-8"))
    dtype = take(length(4)).decode("utf-8")
    payload_length = length(8)
    raw = take(payload_length)
    require(same(actual_shape, shape) and dtype == "torch.float32"
        and payload_length == math.prod(shape)*4, "binary tensor shape/dtype/length differs")
    require(offset == len(frame), "binary frame has undeclared trailing bytes")
    require(raw == expected_raw, "binary frame full tensor bytes differ from selected input")
    framed_hash = hashlib.sha256(len(frame).to_bytes(8, "big") + frame).hexdigest()
    return {"frame_bytes": len(frame), "tensor_payload_bytes": payload_length,
        "frame_sha256": hashlib.sha256(frame).hexdigest(), "traffic_digest": framed_hash}


def resources(row, limit):
    require(row["cuda_initialized"] is False, "CPU diagnostic initialized CUDA")
    require(integer(row["rss_bytes"], 1) and integer(row["peak_rss_bytes"], 1)
        and row["rss_bytes"] <= row["peak_rss_bytes"] <= limit,
        "observed process RSS exceeds bounded host budget")


def trace_tree(events, *, payload_bytes, frame_bytes):
    require(type(events) is list and len(events) == 6, "complete component event tree missing/extra")
    by_id = {}
    for row in events:
        require(integer(row["id"], 1) and row["id"] not in by_id and type(row["role"]) is str and row["role"]
            and (row["parent_id"] is None or integer(row["parent_id"], 1))
            and integer(row["start_ns"], 1) and integer(row["end_ns"], 1) and row["start_ns"] < row["end_ns"]
            and "error" not in row, "invalid/duplicate/exception component event")
        by_id[row["id"]] = row
    require(set(by_id) == set(range(1, 7)) and len({row["role"] for row in events}) == 1,
        "event identities/roles differ")
    # IDs are allocated on entry but rows are appended when calls complete.
    require([r["end_ns"] for r in events] == sorted(r["end_ns"] for r in events), "completed event order differs")
    ordered = sorted(events, key=lambda row: row["id"])
    require([r["start_ns"] for r in ordered] == sorted(r["start_ns"] for r in ordered), "start-allocated event IDs reordered")
    roots = [row for row in events if row["parent_id"] is None]
    require(len(roots) == 1 and roots[0]["name"] == "component_roundtrip", "one actual root roundtrip required")
    root = roots[0]
    top = sorted((row for row in events if row["parent_id"] == root["id"]), key=lambda row: row["start_ns"])
    require([row["name"] for row in top] == list(TOP_LEVEL), "top-level serialize/hash/deserialize order differs")
    require(same(top[1].get("chunks"), 1), "selected traffic hash must process exactly one payload chunk")
    expected_parents = {"serialize_tensor": top[0]["id"], "deserialize_tensor": top[2]["id"]}
    require(len({row["name"] for row in events}) == 6, "component names missing/duplicate")
    for row in events:
        if row is root:
            require("bytes" not in row or same(row["bytes"], payload_bytes), "root byte scope differs")
            continue
        parent = by_id.get(row["parent_id"])
        require(parent is not None and parent["start_ns"] <= row["start_ns"] < row["end_ns"] <= parent["end_ns"],
            "nested span escapes actual parent")
        if row["name"] in expected_parents:
            require(row["parent_id"] == expected_parents[row["name"]]
                and same(row.get("bytes"), payload_bytes), "nested tensor codec parent/bytes differs")
        else:
            require(row in top and same(row.get("bytes"), frame_bytes), "top-level component bytes differ")
    require(all(left["end_ns"] <= right["start_ns"] for left,right in zip(top,top[1:])),
        "top-level component spans overlap")
    root_ns = root["end_ns"] - root["start_ns"]
    top_ns = sum(row["end_ns"] - row["start_ns"] for row in top)
    require(top_ns <= root_ns, "disjoint measured components exceed enclosing roundtrip")
    return {"start_ns": root["start_ns"], "end_ns": root["end_ns"], "roundtrip_ms": root_ns/1e6,
        "disjoint_top_level_ms": {r["name"]:(r["end_ns"]-r["start_ns"])/1e6 for r in top},
        "nested_inclusive_ms": {r["name"]:(r["end_ns"]-r["start_ns"])/1e6 for r in events if r["name"] in expected_parents},
        "unassigned_inside_root_ms": (root_ns-top_ns)/1e6,
        "interpretation": "top-level spans disjoint; codec spans included in parents; remainder is not causal attribution"}


def callables(sources, restoration):
    require(type(sources) is list and type(restoration) is list and len(sources) == len(restoration) == 5
        and {r["name"] for r in sources} == set(WRAPPED)
        and [r["name"] for r in restoration] == [r["name"] for r in reversed(sources)],
        "complete original callable/restoration observations missing or reordered")
    for original, final in zip(reversed(sources), restoration):
        name = original["name"]
        method = "_serialize_tensor" if name == "serialize_tensor" else "_deserialize_tensor" if name == "deserialize_tensor" else name
        module = "djinn.wire.traffic_accounting" if name == "frame_payload_sha256" else "djinn.core.model_execution_serializer"
        qualname = method if name == "frame_payload_sha256" else "ModelExecutionSerializer." + method
        suffix = "/djinn/wire/traffic_accounting.py" if name == "frame_payload_sha256" else "/djinn/core/model_execution_serializer.py"
        require(original["module"] == module and original["qualname"] == qualname
            and original["target"] == module+"."+qualname and final["target"] == original["target"]
            and Path(original["source_file"]).is_absolute() and original["source_file"].endswith(suffix)
            and HEX.fullmatch(original["source_file_sha256"]) and integer(original["first_line"], 1),
            "selected original component callable/source differs")
        for field in ("descriptor_id", "callable_id", "code_id"):
            before, installed = original["before_"+field], original["installed_"+field]
            require(integer(before, 1) and integer(installed, 1) and before != installed
                and same(final["before_"+field], before) and same(final["installed_"+field], installed)
                and same(final["observed_exit_"+field], installed) and same(final["restored_"+field], before),
                "component original/installed/restored identity mismatch")
        require(final["foreign_change"] is False and final["exact_original_restored"] is True,
            "component callable was changed or not restored")
    return {row["name"]: {key: row[key] for key in ("target", "module", "qualname", "source_file",
        "source_file_sha256", "first_line", "before_descriptor_id", "before_callable_id", "before_code_id")} for row in sources}


def reduce_report(report, input_tensor, load_frame, load_output):
    """Raw complete-array diagnostic gate; source/input seals belong to evaluate."""
    checks, rounds, shape, raw, originals = [], [], None, None, None
    def check(name, function):
        try:
            detail = function()
            checks.append(dict(name=name, passed=True, detail=detail))
            return True
        except Exception as exc:
            checks.append(dict(name=name, passed=False, detail=str(exc)))
            return False
    spec = report.get("spec", {})
    def identity():
        nonlocal shape, raw
        shape = specification(spec)
        require(report["schema"] == "r9ah-component-report/1" and report["completed"] is True
            and report["failure"] is None and report["source_unchanged"] is True,
            "component acquisition did not complete with unchanged source")
        raw = tensor_bytes(input_tensor, shape)
        require(len(raw) == spec["input"]["payload_bytes"], "input tensor byte geometry differs")
    check("input_and_scope", identity)
    previous_end, input_pointer, filenames = None, None, []
    check("round_inventory", lambda: require(type(report.get("rounds")) is list
        and [row["name"] for row in report["rounds"]] == list(ROUNDS), "one warmup then one observation required"))
    if shape is not None and raw is not None:
        for index, name in enumerate(ROUNDS):
            row = report.get("rounds", [])[index] if index < len(report.get("rounds", [])) else {}
            frame, parsed, timing = None, None, None
            def frame_check():
                nonlocal frame, parsed
                frame = load_frame(row["frame_file"])
                parsed = parse_frame(frame, shape=shape, metrics=spec["input"]["metrics"], expected_raw=raw)
                require(row["traffic_digest"] == parsed["traffic_digest"], "observed length-prefixed traffic digest differs")
                return parsed
            check(name+".complete_frame_and_hash", frame_check)
            def output_check():
                require(tensor_bytes(load_output(row["tensor_file"]), shape) == raw,
                    "decoded full tensor bytes differ from selected input")
                require(same(row["returned"], dict(metrics=spec["input"]["metrics"], status="success", message=None)),
                    "decoder returned different status/metrics/message")
            check(name+".decoded_output", output_check)
            def trace_check():
                nonlocal timing
                require(parsed is not None, "serialized frame did not qualify")
                timing = trace_tree(row["events"], payload_bytes=len(raw), frame_bytes=parsed["frame_bytes"])
                require(integer(row["evidence_started_ns"], 1) and integer(row["evidence_completed_ns"], 1)
                    and timing["end_ns"] <= row["evidence_started_ns"] < row["evidence_completed_ns"],
                    "evidence written inside component timing interval")
                if previous_end is not None:
                    require(previous_end <= timing["start_ns"], "warmup/observation or evidence order differs")
                return timing
            check(name+".exclusive_and_nested_spans", trace_check)
            def callable_check():
                nonlocal originals
                observed = callables(row["sources"], row["restoration"])
                if originals is not None:
                    require(same(observed, originals), "original callable changed between warmup and observation")
                originals = observed
            check(name+".original_callable_restoration", callable_check)
            def memory_check():
                nonlocal input_pointer
                for key in ("resources_before", "resources_after"):
                    resources(row[key], spec["host_limit_bytes"])
                require(integer(row["input_storage_pointer"], 1) and integer(row["output_storage_pointer"], 1)
                    and row["input_storage_pointer"] != row["output_storage_pointer"], "decoded tensor aliases original input storage")
                if input_pointer is not None:
                    require(row["input_storage_pointer"] == input_pointer, "original input storage changed between rounds")
                input_pointer = row["input_storage_pointer"]
            check(name+".CPU_resource_and_storage", memory_check)
            previous_end = row.get("evidence_completed_ns", previous_end)
            filenames += [row.get("frame_file"), row.get("tensor_file")]
            if timing is not None:
                rounds.append(dict(name=name, **timing))
        check("distinct_complete_evidence", lambda: require(len(filenames) == len(set(filenames)) == 4
            and all(type(name) is str and name and Path(name).name == name for name in filenames),
            "warmup/observed full frame or output evidence missing/aliased"))
    accepted = bool(checks) and all(row["passed"] for row in checks)
    return dict(schema="r9ah-component-reduction/1", accepted=accepted, checks=checks, rounds=rounds,
        capture_custody_qualified=False, full_250MiB_input_qualified=False,
        gpu_executed=False, socket_executed=False, model_executed=False,
        end_to_end_attribution_established=False, statistical_significance=False,
        scope="one CPU component observation after one warmup; not normal-service or model latency")


def source_custody(root, report):
    source = read_json(root/"source_manifest.json")
    entries = source["files"]
    require(source["schema"] == "r9af-source/1" and source["environment"]["cuda_initialized"] is False
        and source["environment"]["torch"] == "2.8.0+cu128" and source["environment"]["transformers"] == "4.44.2",
        "CPU source snapshot/toolchain differs")
    required = {"executed_source/"+name for name in ("djinn/core/model_execution_serializer.py",
        "djinn/core/dtype_registry.py", "djinn/wire/traffic_accounting.py")}
    required |= {"executed_source/OSDI_Evaluation/resubmission_replay/response_attribution/"+name
        for name in ("protocol.py", "tracing.py", "run.py", "reduce.py")}
    require(type(entries) is list and entries and required <= {row["file"] for row in entries}
        and len({row["file"] for row in entries}) == len({row["original"] for row in entries}) == len(entries),
        "required original source snapshot missing/duplicate")
    origin, hashes = Path(source["root"]), {}
    require(origin.is_absolute() and (source["head"] is not None or type(source["origin"]) is dict),
        "source checkout/origin identity missing")
    for row in entries:
        original = Path(row["original"])
        relative = original.relative_to(origin) if original.is_relative_to(origin) else Path("external")/str(original).lstrip("/")
        path = contained(root, row["file"])
        require(row["file"] == "executed_source/"+str(relative) and original.name != ".api.json"
            and path.stat().st_size == row["bytes"] and digest(path) == row["sha256"], "executed source identity differs")
        hashes[str(original)] = row["sha256"]
    boundary = read_json(root/"source_boundary.json")
    require(boundary["unchanged"] is True and len(boundary["rows"]) == len(entries)
        and {row["original"] for row in boundary["rows"]} == set(hashes)
        and all(hashes[row["original"]] == row["expected"] == row["actual"] for row in boundary["rows"]),
        "source boundary missing or changed")
    for row in report["rounds"]:
        for original in row["sources"]:
            require(hashes.get(original["source_file"]) == original["source_file_sha256"],
                "observed original callable does not match sealed source")
    return source


def evaluate(capture):
    """Verify the selected full input, source, complete frames and outputs."""
    import torch
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    root = Path(capture).resolve()
    manifest = verify(root)
    report = read_json(root/"report.json")
    require(same(read_json(root/"spec.json"), report["spec"]), "captured specification differs from report")
    specification(report["spec"], actual=True)
    selected = report["spec"]["input"]
    origin = Path(selected["capture"]).resolve()
    # Verify the referenced manifest plus selected complete artifacts, not
    # unrelated multi-gigabyte responses from the older experiment.
    require(digest(origin/"manifest.json") == selected["manifest_sha256"]
        and digest(origin/"report.json") == selected["report_sha256"], "selected input capture/report identity changed")
    prior_manifest = read_json(origin/"manifest.json")
    roster = prior_manifest["files"]
    require(roster and len({row["file"] for row in roster}) == len(roster), "input seal empty or duplicate")
    def sealed_file(directory, name, rows):
        path = contained(directory, name)
        found = [row for row in rows if row["file"] == name]
        require(len(found) == 1 and same(path.stat().st_size, found[0]["bytes"])
            and digest(path) == found[0]["sha256"], "selected full artifact differs from independent seal")
        return path
    sealed_file(origin, "report.json", roster)
    saved_report = read_json(origin/"report.json")
    require(saved_report["completed"] is True and saved_report["arm"] == "djinn"
        and saved_report["spec"]["mode"] == "pilot", "input is not the completed selected Djinn pilot")
    rows = [row for row in saved_report["episodes"] if row["cut_count"] == 39 and row["warmup"] is False]
    require(len(rows) == 1 and rows[0]["owner"] == selected["owner"] and rows[0]["completed"] is True,
        "selected original cut39 response missing/duplicate")
    metadata = rows[0]["outputs"]["identity"]
    require(all(same(metadata[key], selected[target]) for key,target in (
        ("tensor_file","tensor_file"),("sha256","tensor_sha256"),("shape","shape"),("dtype","dtype"),
        ("bytes","payload_bytes"),("metrics","metrics"),("owner","owner"),("stage","stage"))),
        "prospective input metadata differs from original response")
    input_file = sealed_file(origin, selected["tensor_file"], roster)
    require(digest(input_file) == selected["tensor_sha256"], "selected tensor file identity differs")
    input_tensor = torch.load(input_file, map_location="cpu", weights_only=True)
    def frame_loader(name):
        return sealed_file(root, name, manifest["files"]).read_bytes()
    def output_loader(name):
        return torch.load(sealed_file(root, name, manifest["files"]), map_location="cpu", weights_only=True)
    result = reduce_report(report, input_tensor, frame_loader, output_loader)
    try:
        source_custody(root, report)
        declared = {row[key] for row in report["rounds"] for key in ("frame_file", "tensor_file")}
        require(declared <= {row["file"] for row in manifest["files"]}, "complete output/frame roster missing")
        result["checks"].append(dict(name="selected_input_and_source_custody", passed=True, detail=dict(
            input_manifest_sha256=selected["manifest_sha256"], capture_manifest_sha256=digest(root/"manifest.json"))))
        result["capture_custody_qualified"] = True
        result["full_250MiB_input_qualified"] = result["accepted"]
    except Exception as exc:
        result["checks"].append(dict(name="selected_input_and_source_custody", passed=False, detail=str(exc)))
        result["accepted"] = False
    return result
