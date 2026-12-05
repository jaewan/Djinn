"""Repeat the archived 190-pair Patchscopes comparison on a frozen copy of the selected runtime."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

DEFAULT_RUNTIME = Path(__file__).resolve().parents[2]
DEFAULT_STUDY = DEFAULT_RUNTIME.parent / "workload_validation_20261203"
RUNNER_SHA = "87fd5001d8e18fb17dc163fd1e9356371a842f2f066a48e1e746a72d1ee71f8d"
ORIGINAL_SHA = "4b399de0986f9ff7aef65aa7b0d0a0375e9476dface8e364fe703a6ec6fec9e9"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_sha(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def digest_runtime(source, destination=None):
    files = {}
    for file in sorted(source.rglob("*")):
        if file.is_file() and file.suffix in {".py", ".yaml"} and "__pycache__" not in file.parts:
            name = file.relative_to(source)
            data = file.read_bytes()
            files[name.as_posix()] = sha(data)
            if destination is not None:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    return canonical_sha(files)


def load_driver(study, snapshot):
    runner = study / "validate_patchscopes.py"
    if sha(runner.read_bytes()) != RUNNER_SHA:
        raise ValueError("Archived Patchscopes driver checksum mismatch")
    sys.path.insert(0, str(snapshot))
    import djinn

    if Path(djinn.__file__).resolve().parent != snapshot / "djinn":
        raise ValueError("Runtime was already imported from a different checkout")
    spec = importlib.util.spec_from_file_location("archived_patchscopes", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The historic CLI pins its own runtime. Keep its workload functions, and
    # remove its old search path after importing them against the selected Djinn.
    sys.path.remove(str(module.RUNTIME))
    return module


class LocalLease:
    def register(self, session_id, coordinator, *, epoch):
        return object()

    def unregister(self, session_id, registration):
        pass


def evaluate(runtime, study, required_digest):
    archived = (study / "patchscopes-results.json").read_bytes()
    if sha(archived) != ORIGINAL_SHA:
        raise ValueError("Original Patchscopes measurements checksum mismatch")
    original = json.loads(archived)
    runtime_commit = subprocess.check_output(
        ["git", "-C", runtime, "log", "-1", "--format=%H", "HEAD", "--", "djinn/"], text=True
    ).strip()
    with TemporaryDirectory(prefix="djinn-patchscopes-repeat-") as temporary:
        root = Path(temporary)
        tree_sha = digest_runtime(runtime / "djinn", root / "djinn")
        if tree_sha != digest_runtime(runtime / "djinn"):
            raise ValueError("Runtime changed while copying the source")
        if required_digest and required_digest != tree_sha:
            raise ValueError(f"Expected runtime SHA-256 {required_digest}, found {tree_sha}")
        driver = load_driver(study, root)
        from djinn.frontend.core.activation_patch import verify_patch_reads

        driver.torch.set_num_threads(4)
        driver.torch.set_num_interop_threads(1)
        if driver.torch.cuda.is_available():
            raise RuntimeError("Replay requires a CPU-only process")
        versions = Counter()

        def checked_forward(model, inputs, store):
            directives = driver.pending_directives()
            with driver.ActivationSession(model, directives, store=store) as hooks:
                output = model(**inputs).logits
            metrics = {"activation_captures": hooks.captures, "activation_reads": hooks.reads}
            verify_patch_reads(directives, metrics)
            versions.update(row["version"] for row in hooks.reads)
            driver.settle_captures(metrics)
            return output

        upstream = root / "upstream"
        upstream.mkdir()
        driver.fetch_sources(upstream)
        sys.path.insert(0, str(upstream))
        with (driver.notebook_experiments(upstream) as cases, driver.torch.inference_mode(),
              patch.object(driver, "djinn_forward", checked_forward),
              patch("djinn.core.persistent_state._require_coordinator", return_value=object()),
              patch("djinn.core.session_lease.get_session_lease_renewer", return_value=LocalLease())):
            result = driver.run(cases)

        for name, module in sys.modules.items():
            if name == "djinn" or name.startswith("djinn."):
                path = getattr(module, "__file__", None)
                if path and not Path(path).resolve().is_relative_to(root / "djinn"):
                    raise ValueError(f"{name} imported outside the runtime snapshot")
        if (result["ordinary"] != original["ordinary"] or result["diagnostic"] != original["diagnostic"]
                or versions != {0: 193} or result["summary"]["ordinary_exact"] != {"native": 190, "djinn": 190}
                or result["summary"]["diagnostic_exact"] != {"native": 3, "djinn": 3}):
            raise ValueError("Input, output, donor bytes, native result or version receipt differs")
        rows = [(exp["unpatched"], row["oracle"]) for exp in result["ordinary"] for row in exp["rows"]]
        return dict(
            runtime_git_commit=runtime_commit, runtime_source_sha256=tree_sha,
            archived_driver_sha256=RUNNER_SHA, archived_result_sha256=ORIGINAL_SHA, upstream=driver.UPSTREAM,
            model_revisions=driver.MODELS, python=sys.version.split()[0], torch=driver.torch.__version__,
            transformers=driver.transformers.__version__, device="cpu", threads=driver.torch.get_num_threads(),
            interop_threads=driver.torch.get_num_interop_threads(), receipt_counts_by_version=dict(versions),
            same_ordinary_rows=True, same_diagnostic_rows=True,
            full_logit_changes=sum(base["sha256"] != rec["sha256"] for base, rec in rows),
            top_token_changes=sum(base["final_top1_id"] != rec["final_top1_id"] for base, rec in rows),
            coverage_by_notebook_cell={exp["notebook_cell"]: len(exp["rows"]) for exp in result["ordinary"]},
            **result["summary"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME, help="runtime checkout (default: enclosing worktree)")
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY, help="original workload_validation_20261203 directory")
    parser.add_argument("--require-runtime-sha256", help="restrict replay to the recorded source digest")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.runtime.resolve(), args.study.resolve(), args.require_runtime_sha256), sort_keys=True, indent=2))
