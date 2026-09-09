#!/usr/bin/env python3
"""Audit whether a released operator trace can populate semantic telemetry v1.

This script inventories schemas and join keys.  It never infers PyTorch semantics
from component names or aggregate GPU measurements and never constructs a sealed
natural observation from incomplete public data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PINNED_COMMIT = "0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71"
SCHEMA = "djinn-semantic-public-trace-coverage/v1"


@dataclass(frozen=True)
class TableInventory:
    source_file: str
    member: str
    sha256: str
    columns: tuple[str, ...]
    row_count: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_inventory(
    source_file: Path, member: str, lines: Iterable[str]
) -> TableInventory:
    reader = csv.reader(lines)
    try:
        columns = tuple(next(reader))
    except StopIteration as error:
        raise ValueError(f"empty CSV table: {source_file.name}:{member}") from error
    if not columns or len(columns) != len(set(columns)):
        raise ValueError(f"invalid CSV header: {source_file.name}:{member}")
    rows = sum(1 for _ in reader)
    return TableInventory(source_file.name, member, _sha256(source_file), columns, rows)


def inventory_trace(root: Path) -> tuple[TableInventory, ...]:
    tables: list[TableInventory] = []
    for archive in sorted(root.glob("*.tar.gz")):
        with tarfile.open(archive, "r:gz") as bundle:
            members = [
                item
                for item in bundle.getmembers()
                if item.isfile()
                and item.name.endswith(".csv")
                and not Path(item.name).name.startswith("._")
            ]
            if not members:
                raise ValueError(f"archive contains no CSV table: {archive.name}")
            for member in members:
                stream = bundle.extractfile(member)
                if stream is None:
                    raise ValueError(f"cannot read {archive.name}:{member.name}")
                decoded = (line.decode("utf-8-sig") for line in stream)
                tables.append(_csv_inventory(archive, member.name, decoded))
    # The repository also publishes an unpacked request table.  Deduplicate it
    # when the tar member has the same name and schema.
    request = root / "lora_request_trace.csv"
    if request.exists() and not any(
        item.member == request.name and item.columns == _read_header(request)
        for item in tables
    ):
        with request.open(encoding="utf-8-sig", newline="") as stream:
            tables.append(_csv_inventory(request, request.name, stream))
    if not tables:
        raise ValueError("no released CSV tables found")
    return tuple(tables)


def _read_header(path: Path) -> tuple[str, ...]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return tuple(next(csv.reader(stream)))


def _columns(tables: Iterable[TableInventory]) -> set[str]:
    return {column for table in tables for column in table.columns}


def reduce_coverage(tables: tuple[TableInventory, ...]) -> dict[str, object]:
    columns = _columns(tables)
    has = columns.__contains__
    coverage = {
        "component_display_or_version_id": has("checkpoint_model_version_id"),
        "content_digest": has("component_content_digest"),
        "runtime_digest": has("runtime_digest"),
        "configuration_digest": has("configuration_digest"),
        "request_digest": has("request_digest"),
        "event_id": has("event_id"),
        "component_action": has("component_action"),
        "load_latency": has("value")
        and any("update_latency" in item.member for item in tables),
        "queue_telemetry": {"queue_rt_raw_anon.csv", "queue_size_raw_anon.csv"}
        <= {Path(item.member).name for item in tables},
        "gpu_memory": "pod_gpu_memory_used_bytes_anon.csv"
        in {Path(item.member).name for item in tables},
        "container_time_join": {"container_ip", "timestamp_anon"} <= columns,
        "storage_topology": {"storage_id", "stride", "storage_offset"} <= columns,
        "effect_expected_identity": has("expected_effect_identity_digest"),
        "effect_observed_identity": has("observed_effect_identity_digest"),
        "guard_expected_identity": has("expected_guard_identity_digest"),
        "guard_observed_identity": has("observed_guard_identity_digest"),
        "detached_attestation": has("source_attestation_digest"),
    }
    required = (
        "content_digest",
        "runtime_digest",
        "configuration_digest",
        "request_digest",
        "event_id",
        "component_action",
        "storage_topology",
        "effect_expected_identity",
        "effect_observed_identity",
        "guard_expected_identity",
        "guard_observed_identity",
        "detached_attestation",
    )
    missing = [name for name in required if not coverage[name]]
    return {
        "coverage": coverage,
        "missing_required_fields": missing,
        "verdict": "PUBLIC_TRACE_COMPLETE" if not missing else "PUBLIC_TRACE_INSUFFICIENT",
        "natural_observation_constructible": not missing,
    }


def inspect_commit(trace_root: Path) -> str:
    repository = trace_root.parent
    value = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if value != PINNED_COMMIT:
        raise ValueError(f"trace commit drift: expected {PINNED_COMMIT}, found {value}")
    return value


def build_result(trace_root: Path) -> dict[str, object]:
    commit = inspect_commit(trace_root)
    tables = inventory_trace(trace_root)
    result = reduce_coverage(tables)
    return {
        "schema": SCHEMA,
        "source": "Alibaba GenTD26",
        "source_commit": commit,
        "trace_root_name": trace_root.name,
        "tables": [
            {
                "source_file": item.source_file,
                "member": item.member,
                "sha256": item.sha256,
                "columns": list(item.columns),
                "row_count": item.row_count,
            }
            for item in tables
        ],
        **result,
        "interpretation": (
            "Public production telemetry validates explicit load/memory/queue inputs "
            "but cannot be promoted to a sealed natural PyTorch semantic observation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = build_result(args.trace_root.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
