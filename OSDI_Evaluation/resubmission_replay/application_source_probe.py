"""Bounded source-only N-SCOPE probe; no model execution or dataset filtering.

Inspect one established conversational document-QA benchmark and the candidate
incumbent's actual code. Report missing workload timing/resource observations;
never manufacture an idle distribution from conversational structure.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
import urllib.request
import zipfile

REPO = Path(__file__).resolve().parents[2]
SOURCES = {
    "convfinqa": ("czyssrs/ConvFinQA", "cf3eed2d5984960bf06bb8145bcea5e80b0222a6",
                  ["README.md", "LICENSE", "data.zip"]),
    "lmcache": ("LMCache/LMCache", "16df1bbb35c958e8353ddeeac66b4e6f89c64800",
                ["benchmarks/multi_round_qa/README.md",
                 "benchmarks/multi_round_qa/multi-round-qa.py",
                 "benchmarks/multi_round_qa/data_preprocessing.py",
                 "benchmarks/multi_round_qa/utils.py", "pyproject.toml"]),
    "vllm": ("vllm-project/vllm", "6865e67f0be02d53694517f6f71d7fb96492792d",
             ["vllm/entrypoints/openai/completion/protocol.py",
              "vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py"]),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def keys_recursive(value):
    found = set()
    if isinstance(value, dict):
        found.update(value)
        for child in value.values():
            found.update(keys_recursive(child))
    elif isinstance(value, list):
        for child in value:
            found.update(keys_recursive(child))
    return found


def characterize(records):
    """Schema/content counts only. No semantic dependency or task-quality claim."""
    if not isinstance(records, list) or not records:
        raise ValueError("nonempty conversation split required")
    seen, counts, incomplete = set(), [], []
    for record in records:
        identity = record["id"]
        if identity in seen:
            raise ValueError(f"duplicate conversation id: {identity}")
        seen.add(identity)
        annotation = record["annotation"]
        turns = annotation["dialogue_break"]
        if not turns or not all(isinstance(q, str) and q.strip() for q in turns):
            raise ValueError(f"invalid dialogue: {identity}")
        counts.append(len(turns))
        if len(annotation.get("turn_program", [])) != len(turns) or len(annotation.get("exe_ans_list", [])) != len(turns):
            incomplete.append(identity)
    return {
        "conversations": len(records), "question_turns": sum(counts),
        "turn_count_histogram": dict(sorted(Counter(counts).items())),
        "median_turns": statistics.median(counts),
        "incomplete_program_or_answer_lists": incomplete,
        "observed_field_names_recursive": sorted(keys_recursive(records)),
        "history_necessity": "NOT_ESTABLISHED: annotation shape is not a model/task ablation",
        "native_model_quality": None, "real_idle_distribution": None,
        "observed_live_kv_bytes": None, "competing_demand_trace": None,
        "application_response_requirement": None,
        "performance_pilot_selected": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for name, (repo, revision, paths) in SOURCES.items():
        for path in paths:
            url = f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"
            request = urllib.request.Request(url, headers={"User-Agent": "Djinn-bounded-source-audit"})
            target = args.out / "sources" / name / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(request, timeout=40) as response:
                data = response.read(24 * 1024 * 1024 + 1)
            if len(data) > 24 * 1024 * 1024:
                raise ValueError(f"source exceeds acquisition bound: {url}")
            target.write_bytes(data)
            entry = {"source": name, "revision": revision, "url": url,
                     "local_path": str(target.relative_to(args.out)),
                     "bytes": len(data), "sha256": sha(data)}
            manifest.append(entry)
            print(name, path, len(data), sha(data), flush=True)
            # Preserve each successful acquisition even if a later fetch fails.
            (args.out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    archive = args.out / "sources/convfinqa/data.zip"
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as zf:
        members = [{"name": item.filename, "size": item.file_size} for item in zf.infolist()]
        candidates = [item for item in zf.infolist() if item.filename.endswith("/dev.json")
                      or item.filename == "dev.json"]
        if len(candidates) != 1 or candidates[0].file_size > 64 * 1024 * 1024:
            raise ValueError("expected one bounded development conversation split")
        data = zf.read(candidates[0])
    # Do not extract archive paths; write the selected member to one fixed path.
    (args.out / "dev.json").write_bytes(data)
    records = json.loads(data)
    result = characterize(records)
    result.update({"schema": "djinn-application-source-probe/1", "dataset_split": "dev",
                   "archive_members": members, "selected_member": candidates[0].filename,
                   "split_sha256": sha(data), "sources": manifest,
                   "invocation": sys.argv, "observed_at_utc": datetime.now(timezone.utc).isoformat()})
    # Fixed first three records, not selected for long contexts, memory or outcomes.
    result["source_order_examples"] = [
        {"id": r["id"], "annotation": r["annotation"]} for r in records[:3]]
    local_paths = [Path(__file__), REPO / "djinn/server/gpu_serialization.py",
                   REPO / "djinn/server/server.py", REPO / "djinn/server/hybrid_executor.py"]
    for path in local_paths:
        target = args.out / "local_source" / path.resolve().relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    result["local_source"] = [
        {"path": str(p.resolve().relative_to(REPO)), "sha256": sha(p.read_bytes())} for p in local_paths]
    result["head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("conversations", "question_turns", "median_turns",
                                             "incomplete_program_or_answer_lists", "performance_pilot_selected")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
