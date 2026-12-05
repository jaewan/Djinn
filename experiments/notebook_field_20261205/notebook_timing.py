"""Audit saved kernel timing in the 52 published notebooks of the frozen Djinn census.

Run without arguments to read the immutable public upstream revisions, or supply
--corpus PATH for the archived tensor_state_study_a40_20261202 directory.
No notebook code is executed. The measurement and source checks use the stdlib.
"""

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from urllib.parse import quote
from urllib.request import Request, urlopen


TL = "TransformerLensOrg/TransformerLens"
FV = "ericwtodd/function_vectors"
REVISIONS = {
    TL: "402647fd4d12cf6e3cc94c785e59f427f7491225",
    FV: "fb9eac7b6dc707ea1475a717379916007fe448d5",
    "kmeng01/rome": "0874014cd9837e4365f3e6f3c71400ef11509e04",
    "ndif-team/nnsight": "362198085a8d51db4dec4766b0f76ceae3499170",
}
# The pre-existing census labels these nine sources "cross-cell patch".
PATCH_BOOKS = {
    (FV, "notebooks/fv_demo.ipynb"),
    (TL, "demos/Activation_Patching_in_TL_Demo.ipynb"),
    (TL, "demos/Attribution_Patching_Demo.ipynb"),
    (TL, "demos/Exploratory_Analysis_Demo.ipynb"),
    (TL, "demos/GPT_OSS_Demo.ipynb"),
    (TL, "demos/Main_Demo.ipynb"),
    (TL, "demos/Natural_Language_Autoencoders_Demo.ipynb"),
    (TL, "demos/Patchscopes_Generation_Demo.ipynb"),
    (TL, "demos/direct_path_patching_ioi.ipynb"),
}
MANIFEST_SHA256 = "3af56cf17595cebd5ec3110521122ddc1223d8e93f81df9fa69b8e45d050fce5"
MICROSECOND = timedelta(microseconds=1)
JUNE_URL = ("https://huggingface.co/datasets/JetBrains-Research/JuNE/resolve/"
            "7a8e88e95b2914a2986cdcbc1fcdb4de46605723/data/train-00000-of-00001.parquet")
JUNE_SHA256 = "42a927d4135a9c14bea14bce91f73906b597024cb67dfed5e3ebfbaf1833963a"


def fetch(url):
    request = Request(url, headers={"User-Agent": "djinn-public-notebook-audit"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def corpus_files(corpus):
    if corpus:
        manifest = json.loads((corpus / "protocols/public-corpus.json").read_bytes())
        files = manifest["files"]
    else:
        files = []
        for repo, commit in REVISIONS.items():
            tree = json.loads(fetch(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"))
            if tree["truncated"]:
                raise ValueError(f"Incomplete upstream tree for {repo}")
            for item in tree["tree"]:
                if item["type"] == "blob" and item["path"].endswith(".ipynb"):
                    files.append(dict(repo=repo, commit=commit, path=item["path"],
                                      blob=item["sha"], bytes=item["size"]))
    files.sort(key=lambda item: (item["repo"], item["path"]))
    parts = [(r["repo"], r["commit"], r["path"], r["blob"], str(r["bytes"])) for r in files]
    payload = "".join("\t".join(part) + "\n" for part in parts).encode()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Notebook set, source revision, size or Git object differs from the frozen census")
    return files


def read_book(item, corpus):
    repo, path, commit = (item[k] for k in ("repo", "path", "commit"))
    if corpus:
        data = (corpus / "source" / repo / path).read_bytes()
    else:
        data = fetch(f"https://raw.githubusercontent.com/{repo}/{commit}/{quote(path)}")
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != item["blob"] or len(data) != item["bytes"]:
        raise ValueError(f"Original notebook differs: {repo}/{path}")
    return json.loads(data)["cells"]


def timestamps(cell):
    return cell.get("metadata", {}).get("execution", {})


def distribution(gaps):
    if not gaps:
        return {"adjacent_code_cell_pairs": 0}
    return dict(adjacent_code_cell_pairs=len(gaps), minimum_us=min(gaps),
                median_us=median(gaps), maximum_us=max(gaps),
                negative=sum(x < 0 for x in gaps), above_100ms=sum(x > 100_000 for x in gaps))


def printed_text(cell):
    return "".join("".join(out.get("text", [])) for out in cell.get("outputs", []))


def original_science_example(cells):
    # These are printed predictions from the authors' saved outputs. The first
    # prompt receives both the baseline and the clamped treatment in cell 12.
    device_row = printed_text(cells[4]).strip()
    lines = [line.strip() for line in printed_text(cells[12]).splitlines() if line.strip()]
    if not (lines[1].startswith("baseline :") and lines[2].startswith("clamped  :")):
        raise ValueError("Unexpected prompt/baseline/treatment output in the saved Jacobian Lens run")
    return dict(
        repo=TL, path="demos/Jacobian_Lens_Demo.ipynb", device_cell=4, treatment_cell=12,
        model_device_output=device_row,
        prompt=ast.literal_eval(lines[0]), baseline_top1=ast.literal_eval(lines[1].split(":", 1)[1])[0],
        clamped_top1=ast.literal_eval(lines[2].split(":", 1)[1])[0],
        busy=timestamps(cells[12])["iopub.status.busy"], idle=timestamps(cells[12])["iopub.status.idle"],
    )


def audit(corpus):
    files = corpus_files(corpus)
    counts = defaultdict(int)
    totals, patch_totals, timed_patches, unusual = [], [], [], []
    original = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for item, cells in zip(files, pool.map(lambda f: read_book(f, corpus), files)):
            repo, path = item["repo"], item["path"]
            codes = [(index, c) for index, c in enumerate(cells) if c["cell_type"] == "code"]
            counts["code_cells"] += len(codes)
            with_clocks = sum("iopub.status.busy" in timestamps(c) and "iopub.status.idle" in timestamps(c)
                              for _, c in codes)
            counts["code_cells_with_busy_and_idle"] += with_clocks
            counts["notebooks_with_busy_and_idle"] += bool(with_clocks)
            gaps = []
            for (left_index, left), (right_index, right) in zip(codes, codes[1:]):
                end = timestamps(left).get("iopub.status.idle")
                start = timestamps(right).get("iopub.status.busy")
                if end is None or start is None:
                    continue
                gap = (datetime.fromisoformat(start) - datetime.fromisoformat(end)) // MICROSECOND
                gaps.append(gap)
                if gap < 0 or gap > 100_000:
                    unusual.append(dict(repo=repo, path=path, left=left_index, right=right_index,
                                        left_count=left.get("execution_count"), right_count=right.get("execution_count"),
                                        previous_idle=end, following_busy=start, gap_us=gap))
            totals.extend(gaps)
            if (repo, path) in PATCH_BOOKS:
                counts["cross_cell_patch_notebooks"] += 1
                if with_clocks:
                    timed_patches.append(dict(path=path, **distribution(gaps)))
                    patch_totals.extend(gaps)
            if (repo, path) == (TL, "demos/Jacobian_Lens_Demo.ipynb"):
                original = original_science_example(cells)
    return dict(
        manifest_sha256=MANIFEST_SHA256, upstream_commits=REVISIONS,
        notebooks=len(files), **counts, all_adjacent=distribution(totals),
        timed_cross_cell_patch=timed_patches, all_cross_cell_patch_adjacent=distribution(patch_totals),
        gaps_outside_0_to_100ms=unusual, original_gpu_science_example=original,
    )


def june_revision():
    """Check the original two model fits and their subsequent reads from the public study."""
    import pyarrow.parquet as pq

    data = fetch(JUNE_URL)
    if hashlib.sha256(data).hexdigest() != JUNE_SHA256:
        raise ValueError("Original JuNE release checksum differs")
    rows = pq.read_table(io.BytesIO(data)).to_pylist()
    by_id = {r["action_id"]: r for r in rows}
    operations = {"old_fit": (12118, 12119), "old_read": (12120, 12122),
                  "revised_fit": (12123, 12281), "peer": (12282, 12283), "revised_read": (12284, 12285)}
    trace = {}
    for name, (start_id, finish_id) in operations.items():
        offer, done = by_id[start_id], by_id[finish_id]
        fields = ("user_id", "session_id", "kernel_id", "cell_index", "cell_source")
        if (any(offer[f] != done[f] for f in fields) or offer["event"] != "execute"
                or done["event"] != "finished_execute" or offer["time"] >= done["time"]
                or any(o["output_type"] == "error" for o in json.loads(done["cell_output"]))):
            raise ValueError(f"Unverified cell at {start_id}")
        trace[name] = dict(offer=start_id, finish=finish_id, start=offer["time"], end=done["time"])

    owner = by_id[operations["old_fit"][0]]
    lifecycle = {"execute", "finished_execute", "kernel_restarting", "kernel_interrupting", "error"}
    observed_owner = sorted(r["action_id"] for r in rows if r["event"] in lifecycle and
                            trace["old_fit"]["start"] <= r["time"] <= trace["revised_read"]["end"] and
                            all(r[k] == owner[k] for k in ("user_id", "session_id", "kernel_id")))
    if observed_owner != sorted(i for op, ids in operations.items() if op != "peer" for i in ids):
        raise ValueError("Additional owner execution or kernel lifecycle event in the selected interval")
    if (by_id[operations["peer"][0]]["user_id"] == owner["user_id"]
            or not trace["revised_fit"]["end"] < trace["peer"]["start"] < trace["peer"]["end"] < trace["revised_read"]["start"]):
        raise ValueError("Peer identity or timing differs")

    for name in ("old_fit", "revised_fit"):
        src = by_id[operations[name][0]]["cell_source"]
        assignment, fit = ast.parse(src).body
        kwargs = {k.arg: ast.literal_eval(k.value) for k in assignment.value.keywords}
        if (not isinstance(assignment, ast.Assign) or assignment.value.func.id != "CatBoostClassifier"
                or assignment.targets[0].id != "catboost_clf" or "task_type" in kwargs
                or ast.unparse(fit.value.func) != "catboost_clf.fit"):
            raise ValueError("Unrecognized estimator assignment or fit")
        trace[name]["iterations"] = kwargs["iterations"]
    old_read = by_id[operations["old_read"][0]]["cell_source"]
    new_read = by_id[operations["revised_read"][0]]["cell_source"]
    if old_read != new_read or ast.unparse(ast.parse(new_read).body[0].value) != "catboost_clf.predict(pool_val)":
        raise ValueError("Different read target or evaluation code")
    return dict(parquet_sha256=JUNE_SHA256, events=trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--corpus", type=Path, help="read the archived notebook corpus without network access")
    modes.add_argument("--june", action="store_true", help="audit the separate JuNE human revision (requires PyArrow and internet)")
    args = parser.parse_args()
    print(json.dumps(june_revision() if args.june else audit(args.corpus), indent=2, sort_keys=True))
