"""Determine an entitlement solely from measured capacity and exact handoffs."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys

from djinn.server.gpu_reservation import GpuReservationRejected
from experiments.backing_actions.handoff import RetainedDecodeFits, run
from experiments.backing_actions.study import parse_args


def probe(args):
    try:
        receipts = asyncio.run(run(args))
    except RetainedDecodeFits as error:
        result = dict(kind="retained_fits", provider=error.adapter, destination=error.destination,
                      before=error.before, margin=error.margin)
    except GpuReservationRejected as error:
        if error.reason != "physical_hbm_reservation":
            raise
        result = dict(kind="insufficient", refusal=error.response())
    except Exception as error:
        import traceback
        import torch
        if not isinstance(error, torch.OutOfMemoryError):
            raise
        result = dict(kind="insufficient", error=str(error), traceback=traceback.format_exc())
    else:
        if set(receipts) != {"djinn-cpu","djinn-absent","native-cpu","native-absent"}:
            raise RuntimeError("missing independently verified handoff")
        result = dict(kind="qualified", receipts=receipts)
    result["cap"] = args.cap
    with args.output.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"))


def bracket(folder, shared):
    folder.mkdir(exist_ok=True)
    cap = 16.5
    probes = {}
    for _ in range(24):
        path = folder / f"probe-{cap:g}.json"
        if not path.exists():
            subprocess.run([sys.executable,"-B","-m",__spec__.name,*shared,"--cap",str(cap),
                            "--output",str(path)], check=True)
        result = json.loads(path.read_bytes())
        if result["cap"] != cap or cap in probes:
            raise RuntimeError("duplicate or changed probe")
        probes[cap] = result["kind"]
        print("capacity preflight", cap, result["kind"], flush=True)
        if result["kind"] == "qualified":
            choice = dict(cap=cap, qualified=True)
            break
        lower = max((x for x, y in probes.items() if y == "insufficient"), default=None)
        upper = min((x for x, y in probes.items() if y == "retained_fits"), default=None)
        if lower is not None and upper is not None:
            if not lower < upper:
                raise RuntimeError(f"nonmonotone pressure probes {probes}")
            if (upper-lower)*1024 <= 1:
                choice = dict(cap=upper, qualified=False, reason="no common handoff within 1 MiB")
                break
            cap = (lower + upper) / 2
        else:
            cap += .25 if upper is None else -.25
        if not 15 <= cap <= 19.5:
            raise RuntimeError(f"no common capacity bracket: {probes}")
    else:
        raise RuntimeError(f"preflights exhausted: {probes}")
    with (folder / "choice.json").open("w") as stream:
        json.dump(dict(choice, probes=probes), stream, indent=2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["bracket"]:
        bracket(Path(sys.argv[2]), sys.argv[3:])
    else:
        probe(parse_args())
