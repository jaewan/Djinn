#!/usr/bin/env python3
"""Strict reducer for the frozen six natural-workload acceptance gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


WORKLOADS = (
    "rnn_word_lm",
    "emformer_online_asr",
    "sd15_ddim",
    "dqn_cartpole",
    "pyg_tgn",
    "botorch_closed_loop",
)
PROTOCOL_COMMIT = "2d0a544823732b96cef323f71f43b7969677c51d"
ADAPTER_SHA256 = "1df7e4125d6b709f66d31c192ca290bd4f05199877dae5c56f55d439ae278185"
STUDY_SEED = 2026081501
SCHEMA = "djinn-six-natural-gate-v1"
EXPECTED_ENVIRONMENT = {
    "python": "3.11.0 (main, Apr  8 2024, 16:28:43) [GCC 9.4.0]",
    "torch": "2.8.0+cu128",
    "cuda": "12.8",
    "gpu": "NVIDIA A40",
}
SOURCE_PROVENANCE = {
    "rnn_word_lm": ("pytorch_examples", "acc295dc7b90714f1bf47f06004fc19a7fe235c4", "3d653fcd8c5b40fa99907c982c6e80135069b7c61e4dfeb569a23f675723e584"),
    "emformer_online_asr": ("pytorch_audio", "eaa9e4e4dd413dca1084116581dc84fad403db3b", "1246ee890851ccde0a668e271fe77c8a426f312f44786a7053e30c13bf59e92b"),
    "sd15_ddim": ("diffusers", "7685bffe89041496c2c0ae07ea933df1c80d1f43", "eb3585656097fa7a3bbfa2749edfeaec4d2252bee84c4f538ed05fa9aa9d82c3"),
    "dqn_cartpole": ("pytorch_tutorials", "4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531", "c273ee5fac1e05fa959e7324a34e56dc20b50e7b48e2598a86d954ea272c57fe"),
    "pyg_tgn": ("pytorch_geometric", "cc678a392255a1467872f54582724b8dce434603", "199f599fd90d6def26cb4e5df31e6bc15d7f98fb86f598f2c1f8b520aedb8d96"),
    "botorch_closed_loop": ("botorch", "db15bbc49e347bdf226a3f47db8c6d3a8506934d", "bc8490b66051b80878079b6095c3f25e7abbfc4961490d1756440d51e5928f3b"),
}
TERMINAL_STATUSES = {"passed_native_oracle", "unsupported_contract", "reproduction_failed", "protocol_incompatible"}


def _require_finite(value: object, location: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite value at {location}")
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_finite(item, f"{location}[{index}]")


def reduce_gate(directory: Path) -> dict:
    allowed_json = {f"{workload}.json" for workload in WORKLOADS} | {"summary.json"}
    unexpected = sorted(path.name for path in directory.glob("*.json") if path.name not in allowed_json)
    if unexpected:
        raise ValueError(f"unexpected JSON receipt(s): {', '.join(unexpected)}")
    receipts = []
    for workload in WORKLOADS:
        path = directory / f"{workload}.json"
        if not path.is_file():
            raise ValueError(f"missing receipt: {path.name}")
        receipt = json.loads(path.read_text())
        _require_finite(receipt, path.name)
        if receipt.get("workload") != workload:
            raise ValueError(f"workload mismatch in {path.name}")
        if receipt.get("schema") != SCHEMA:
            raise ValueError(f"schema mismatch in {path.name}")
        if receipt.get("protocol_commit") != PROTOCOL_COMMIT:
            raise ValueError(f"protocol mismatch in {path.name}")
        if receipt.get("adapter_sha256") != ADAPTER_SHA256:
            raise ValueError(f"adapter mismatch in {path.name}")
        if receipt.get("study_seed") != STUDY_SEED:
            raise ValueError(f"study seed mismatch in {path.name}")
        for key, expected in EXPECTED_ENVIRONMENT.items():
            if receipt.get(key) != expected:
                raise ValueError(f"environment mismatch for {key} in {path.name}")
        directory_name, commit, tree_hash = SOURCE_PROVENANCE[workload]
        source = receipt.get("source") or {}
        expected_source = {
            "directory": directory_name,
            "commit": commit,
            "git_tree_listing_sha256": tree_hash,
        }
        if source != expected_source:
            raise ValueError(f"source provenance mismatch in {path.name}")
        if receipt.get("status") not in TERMINAL_STATUSES:
            raise ValueError(f"non-terminal status in {path.name}")
        if receipt["status"] == "unsupported_contract" and receipt.get("contract_status") != "unsupported_contract":
            raise ValueError(f"inconsistent unsupported-contract status in {path.name}")
        if receipt["status"] == "passed_native_oracle" and receipt.get("native_oracle_status") != "passed_pause_serialize_restore":
            raise ValueError(f"incomplete native oracle in {path.name}")
        if receipt.get("contract_status") == "admitted" and receipt["status"] != "passed_native_oracle":
            raise ValueError(f"inconsistent admitted status in {path.name}")
        if receipt["status"] == "reproduction_failed" and not receipt.get("error"):
            raise ValueError(f"missing reproduction error in {path.name}")
        if receipt["status"] not in {"reproduction_failed", "protocol_incompatible"}:
            if receipt.get("boundaries") != 10:
                raise ValueError(f"wrong boundary count in {path.name}")
            times = receipt.get("transition_ms")
            if not isinstance(times, list) or len(times) != 10:
                raise ValueError(f"wrong timing count in {path.name}")
            if not all(isinstance(value, (int, float)) and value >= 0 for value in times):
                raise ValueError(f"invalid timing in {path.name}")
        receipts.append(receipt)

    executed = [item for item in receipts if item.get("boundaries") == 10]
    full_oracle = [
        item for item in receipts
        if item.get("native_oracle_status") == "passed_pause_serialize_restore"
    ]
    structural = [item for item in executed if item.get("structural_opportunity") is True]
    admitted = [item for item in receipts if item.get("contract_status") == "admitted"]
    authorized = [item for item in admitted if item in full_oracle]
    per_workload = []
    for item in receipts:
        times = item.get("transition_ms") or []
        per_workload.append(
            {
                "workload": item["workload"],
                "terminal_status": item["status"],
                "native_oracle_status": item.get("native_oracle_status"),
                "boundaries": item.get("boundaries", 0),
                "mutable_device_unique_storage_bytes": (item.get("inventory") or {}).get(
                    "device_unique_storage_bytes"
                ),
                "structural_opportunity": item.get("structural_opportunity"),
                "contract_status": item.get("contract_status"),
                "diagnostic_median_transition_ms": statistics.median(times) if times else None,
            }
        )
    return {
        "schema": "djinn-six-natural-gate-summary-v1",
        "protocol_commit": PROTOCOL_COMMIT,
        "workload_count": len(receipts),
        "executed_ten_boundaries_count": len(executed),
        "full_pause_restore_oracle_count": len(full_oracle),
        "structural_opportunity_count": len(structural),
        "current_contract_admitted_count": len(admitted),
        "comparative_campaign_authorized_count": len(authorized),
        "comparative_campaign_authorized": bool(authorized),
        "per_workload": per_workload,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = reduce_gate(args.directory)
    encoded = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    args.output.write_bytes(encoded)
    print(encoded.decode(), end="")
    print("summary_sha256", hashlib.sha256(encoded).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
