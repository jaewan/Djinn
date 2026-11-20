"""CPU-only native SigPy state-lifecycle screen; see PROTOCOL.md."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import scipy.sparse.linalg as spla
import sigpy as sp
import sigpy.mri as mr


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def reachable_arrays(root):
    """Inventory arrays in this native app's explicit Python object graph."""
    seen_objects, stores, rows = set(), {}, []

    def walk(value, path):
        if isinstance(value, np.ndarray):
            base = value
            while isinstance(base.base, np.ndarray):
                base = base.base
            key = (int(base.__array_interface__["data"][0]), int(base.nbytes))
            if key not in stores:
                stores[key] = len(stores)
            rows.append({"path": path, "shape": list(value.shape),
                         "dtype": str(value.dtype), "logical_bytes": value.nbytes,
                         "storage": stores[key], "backing_bytes": base.nbytes})
            return
        if id(value) in seen_objects:
            return
        seen_objects.add(id(value))
        if isinstance(value, dict):
            for name, child in value.items():
                walk(child, f"{path}.{name}")
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")
        elif type(value).__module__.startswith("sigpy") and hasattr(value, "__dict__"):
            walk(vars(value), path)

    walk(root, "app")
    return {"unique_backing_bytes": sum(key[1] for key in stores),
            "unique_storages": len(stores), "array_references": rows}


def checkpoint(alg):
    return {name: np.array(getattr(alg, name), copy=True) for name in
            ("x", "r", "p", "rzold", "alpha", "resid", "iter", "max_iter",
             "tol", "not_positive_definite")}


def serialize(state):
    stream = io.BytesIO()
    np.savez(stream, **state)
    return stream.getvalue()


def deserialize(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as values:
        return {name: values[name].copy() for name in values.files}


def restore(app, state):
    alg = app.alg
    # Preserve the observable app.x/alg.x alias and private independent r/p.
    np.copyto(alg.x, state["x"])
    alg.r = state["r"].copy()
    alg.p = state["p"].copy()
    for name in ("rzold", "alpha"):
        setattr(alg, name, state[name][()])
    for name in ("resid", "tol"):
        setattr(alg, name, float(state[name]))
    for name in ("iter", "max_iter"):
        setattr(alg, name, int(state[name]))
    alg.not_positive_definite = bool(state["not_positive_definite"])
    assert app.x is alg.x


def continue_native(app):
    trace = []
    while not app.alg.done():
        app.alg.update()
        trace.append({"iteration": app.alg.iter, "residual": app.alg.resid})
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Refusing to overwrite an acquisition directory")
    args.out.mkdir(parents=True)
    out = args.out
    assert sp.__version__ == "0.1.27"

    # This seal is written before any phantom/solver execution.
    source = out / "source"
    source.mkdir()
    for name in ("native_sense.py", "PROTOCOL.md"):
        shutil.copy2(Path(__file__).with_name(name), source / name)
    upstream = Path(sp.__file__).parent
    for path in upstream.rglob("*.py"):
        target = source / "sigpy" / path.relative_to(upstream)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    source_manifest = {str(p.relative_to(out)): digest(p)
                       for p in source.rglob("*") if p.is_file()}
    write_json(out / "SOURCE_MANIFEST.json", source_manifest)
    versions = {name: importlib.metadata.version(name) for name in
                ("sigpy", "numpy", "scipy", "numba", "llvmlite", "pywavelets", "tqdm")}
    write_json(out / "COMMAND.json", {
        "argv": sys.argv, "python": sys.executable, "platform": platform.platform(),
        "versions": versions, "source_sealed_before_solver": True,
        "started_unix": time.time(), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "device": "CPU", "gpu_acquisition": False,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}})

    shape, coils, lamda, max_iter, cut = (128, 128), 8, 0.01, 120, 5
    phantom = sp.shepp_logan(shape).astype(np.complex64)
    maps = mr.birdcage_maps((coils, *shape), dtype=np.complex64)
    mask = np.zeros(shape, np.float32)
    mask[::4, :] = 1
    mask[56:72, :] = 1
    acquisition_operator = mr.linop.Sense(maps, weights=mask)
    observed = acquisition_operator(phantom)
    input_hashes = {name: array_digest(value) for name, value in
                    (("phantom", phantom), ("maps", maps), ("mask", mask), ("y", observed))}
    np.savez(out / "INPUTS.npz", phantom=phantom, maps=maps, mask=mask, y=observed)

    def make(x=None, tol=0):
        return mr.app.SenseRecon(observed, maps, weights=mask, lamda=lamda,
                                x=x, max_iter=max_iter, tol=tol, show_pbar=False,
                                device=sp.cpu_device)

    prepared = make()
    bnorm = float(np.linalg.norm(prepared.alg.b))
    tol = bnorm * 1e-6
    del prepared
    reference = make(tol=tol)
    started = time.perf_counter()
    expected = reference.run().copy()
    reference_run_ms = (time.perf_counter() - started) * 1000

    original = make(tol=tol)
    prefix_trace = []
    for _ in range(cut):
        assert not original.alg.done(), "Native solver finished before declared cut"
        original.alg.update()
        prefix_trace.append({"iteration": original.alg.iter, "residual": original.alg.resid})
    inventory = reachable_arrays(original)
    state = checkpoint(original.alg)
    suffix_trace = continue_native(original)
    assert np.array_equal(expected, original.x)
    del original

    samples = []
    for _ in range(7):
        started = time.perf_counter()
        blob = serialize(state)
        middle = time.perf_counter()
        decoded = deserialize(blob)
        ended = time.perf_counter()
        assert all(np.array_equal(state[k], decoded[k]) for k in state)
        samples.append({"serialize_ms": (middle - started) * 1000,
                        "deserialize_ms": (ended - middle) * 1000})
    (out / "CHECKPOINT.npz").write_bytes(blob)

    resumed = make(tol=tol)
    restore(resumed, decoded)
    resumed_trace = continue_native(resumed)
    exact_resume = np.array_equal(expected, resumed.x) and suffix_trace == resumed_trace
    assert exact_resume
    image_only = make(x=state["x"].copy(), tol=tol)
    image_only_trace = continue_native(image_only)
    zero_restart = make(tol=tol)
    continue_native(zero_restart)
    assert np.array_equal(expected, zero_restart.x)

    bad = make(tol=tol)
    restore(bad, decoded)
    bad.alg.iter = max_iter
    assert bad.alg.done()

    def quality(app):
        return {"relative_normal_residual": float(np.linalg.norm(app.alg.A(app.x) - app.alg.b) / bnorm),
                "phantom_nrmse": float(np.linalg.norm(app.x - phantom) / np.linalg.norm(phantom)),
                "objective": float(app.objective()), "iterations": app.alg.iter}

    scipy_calls = [0]
    def matvec(flat):
        scipy_calls[0] += 1
        return reference.alg.A(flat.reshape(shape)).ravel()
    linear = spla.LinearOperator((phantom.size, phantom.size), matvec=matvec, dtype=np.complex64)
    independent, info = spla.cg(linear, reference.alg.b.ravel(), rtol=1e-6, atol=0,
                               maxiter=max_iter)
    independent = independent.reshape(shape)
    independent_error = float(np.linalg.norm(independent - expected) / np.linalg.norm(expected))
    assert info == 0 and independent_error < 2e-5
    qualities = {name: quality(app) for name, app in
                 (("uninterrupted", reference), ("full_checkpoint", resumed),
                  ("image_only", image_only), ("zero_restart", zero_restart),
                  ("bad_iteration_metadata", bad))}
    assert all(qualities[name]["relative_normal_residual"] <= 2e-6 for name in
               ("uninterrupted", "full_checkpoint", "image_only", "zero_restart"))
    assert qualities["bad_iteration_metadata"]["relative_normal_residual"] > 2e-6
    assert input_hashes == {name: array_digest(value) for name, value in
                           (("phantom", phantom), ("maps", maps), ("mask", mask), ("y", observed))}
    np.savez(out / "OUTPUTS.npz", native=expected, resumed=resumed.x,
             image_only=image_only.x, scipy=independent)
    result = {
        "scope": "CPU native SigPy application on constructed numerical phantom",
        "configuration": {"shape": shape, "coils": coils, "dtype": str(phantom.dtype),
                          "sampled_fraction": float(mask.mean()), "lambda": lamda,
                          "max_iterations": max_iter, "checkpoint_after": cut,
                          "relative_target": 1e-6, "quality_gate": 2e-6},
        "input_hashes": input_hashes, "quality": qualities,
        "checkpoint": {"x_r_p_bytes": sum(state[name].nbytes for name in ("x", "r", "p")),
                       "all_state_payload_bytes": sum(value.nbytes for value in state.values()),
                       "npz_bytes": len(blob), "fields": list(state),
                       "image_only_bytes": state["x"].nbytes,
                       "full_continuation_steps": len(resumed_trace),
                       "image_only_continuation_steps": len(image_only_trace),
                       "exact_final_and_trace": exact_resume,
                       "app_x_alias_preserved": resumed.x is resumed.alg.x,
                       "serialization_samples": samples},
        "reachable_inventory_at_checkpoint": inventory,
        "independent_scipy": {"status": info, "normal_operator_calls": scipy_calls[0],
                              "relative_difference_from_native": independent_error},
        "native_run_ms_diagnostic": reference_run_ms,
        "trace": {"prefix": prefix_trace, "suffix": suffix_trace, "resumed": resumed_trace,
                  "image_only": image_only_trace},
        "checks_passed": True, "gpu_acquisition": False,
        "interpretation": "Native checkpoint continuity passes; no capacity or Djinn benefit measured"}
    write_json(out / "RESULT.json", result)
    write_json(out / "ARTIFACT_MANIFEST.json", {str(p.relative_to(out)): digest(p)
                                               for p in out.rglob("*") if p.is_file()})
    print(json.dumps({"out": str(out), "quality": qualities, "exact_resume": exact_resume,
                      "state_bytes": result["checkpoint"]["all_state_payload_bytes"],
                      "reachable_bytes": inventory["unique_backing_bytes"],
                      "native_run_ms": reference_run_ms}, indent=2))


if __name__ == "__main__":
    main()
