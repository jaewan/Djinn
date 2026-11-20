"""Why does phi2 retire in 27 s when larger models retire in 6?

E1 setup registers then retires each model. Its recorded turnover times are
llama7b 6.33 s (13.48 GB), mistral7b 5.86 s (14.48 GB), phi2 27.00 s (5.56 GB)
-- the smallest payload taking 4.6x the largest. A fixed-per-tensor-plus-
bandwidth model fits llama and mistral and is inconsistent for phi2 (solving the
three gives a negative bandwidth), so phi2 is anomalous beyond both its size and
its tensor count.

Two explanations remain and a permutation separates them:

  structural  phi2's own shape (453 tensors, many small, biases everywhere)
              makes its retirement slow wherever it runs
  positional  retirement cost depends on accumulated cache/ring/host state, and
              phi2 is simply third

  python retire_probe.py <out_dir> <name> <model_key>[,<model_key>...]

Run the same models in different orders; compare each model's retirement across
positions. Register uses the ring path (GENIE_VMU_RING_THRESHOLD=0) because that
is the path E1 retired from.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from OSDI_Evaluation.resubmission_replay.setup_attribution.measure import (  # noqa: E402
    MODELS, _load, _payload_bytes, _rss_peak_bytes, _assert_runtime_under_test, warm_page_cache,
)


def _quiescent(*_args, **_kwargs):
    """The permit validator is assertion-style: raise on unmet obligations, return None.

    Returning True is explicitly rejected, because a truthy return is not
    evidence that a validator checked anything. This probe drives one model at a
    time in a single thread with no service, no sessions and no queued work, so
    there is nothing to exclude -- which is exactly why it is a probe and not a
    service path.
    """
    return None


def run(out: Path, name: str, keys: list[str]):
    import torch
    # Use the process VMU singleton, not a private instance: the ring
    # attachment path fetches the singleton, so a second VMU would be sized
    # against whatever the first already reserved and its Text segment comes
    # out roughly half as large -- which is why an explicit ring request could
    # not be satisfied.
    from djinn.backend.runtime.unified_vmu import get_vmu
    from djinn.server.model_cache_v23 import ModelCacheV23

    origin = _assert_runtime_under_test()
    record = dict(schema="djinn-retire-probe/1", name=name, order=keys, djinn_origin=origin,
                  gpu=torch.cuda.get_device_name(0), steps=[],
                  environment={k: v for k, v in os.environ.items()
                               if k.startswith(("DJINN_", "GENIE_"))})
    vmu = get_vmu(0)
    cache = ModelCacheV23(vmu=vmu)

    for position, key in enumerate(keys):
        model_id, revision = MODELS[key]
        model, load_ns = _load(model_id, revision, torch)
        fingerprint = f"probe-{key}"

        began = time.monotonic_ns()
        # The roster keys off the upstream model id, not the trace nickname.
        registered = cache.register_model(fingerprint, model, model_id=model_id)
        torch.cuda.synchronize()
        register_ns = time.monotonic_ns() - began

        step = dict(model=key, position=position, registered=bool(registered),
                    payload_bytes=_payload_bytes(model, torch), load_ns=load_ns,
                    register_ns=register_ns,
                    tensors=len(list(model.named_parameters(remove_duplicate=False)))
                            + len(list(model.named_buffers(remove_duplicate=False))),
                    gpu_allocated_before_retire=torch.cuda.memory_allocated(0),
                    gpu_reserved_before_retire=torch.cuda.memory_reserved(0),
                    host_rss_before_retire=_rss_peak_bytes())
        if registered:
            began = time.monotonic_ns()
            try:
                with cache.ring_turnover_scope(
                        fingerprint, assert_quiescent=_quiescent) as permit:
                    receipt = cache.retire_ring_model(fingerprint, permit=permit)
                torch.cuda.synchronize()
                step["retire_ns"] = time.monotonic_ns() - began
                step["receipt"] = {k: v for k, v in receipt.items()
                                   if isinstance(v, (int, float, bool, str))}
            except Exception as exc:
                step["retire_ns"] = time.monotonic_ns() - began
                step["retire_error"] = repr(exc)
        step.update(gpu_allocated_after=torch.cuda.memory_allocated(0),
                    gpu_reserved_after=torch.cuda.memory_reserved(0),
                    host_rss_after=_rss_peak_bytes())
        record["steps"].append(step)
        gb = step["payload_bytes"] / 1e9
        ret = step.get("retire_ns", 0) / 1e9
        print(f"[{name}] pos {position} {key:>10}  {gb:5.2f} GB  {step['tensors']:>4} tensors  "
              f"register {register_ns/1e9:7.3f} s  retire {ret:7.3f} s  "
              f"{gb/ret if ret else 0:5.2f} GB/s" + (f"  ERROR {step['retire_error'][:60]}"
                                                     if "retire_error" in step else ""))
        del model

    (out / f"retire_{name}.json").write_text(json.dumps(record, indent=2, default=repr))


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    out = Path(argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    warm_page_cache()
    run(out, argv[2], [k.strip() for k in argv[3].split(",") if k.strip()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
