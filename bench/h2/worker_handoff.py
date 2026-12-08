"""Exercise cross-application displacement through two deployed V1 wire endpoints."""
import argparse
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from h2.paths import RUNTIME
from h2.reference import visible_digest
from runners.djinn.runner import raw_rpc
from runners.h2_followup import FollowupRunner, fingerprint
from workload.trace import clamp_ids, context_ids, unit_ids

MIB = 1 << 20
VISION = "gallery-imagenet-vit"


def pixels(model, frame):
    from PIL import Image
    from transformers import ViTImageProcessor
    with Image.open(frame) as image:
        inputs = ViTImageProcessor.from_pretrained(model, local_files_only=True)(image.convert("RGB"), return_tensors="pt")
    return inputs["pixel_values"].to(torch.float16)


def oracle(model, frame, out):
    from transformers import ViTForImageClassification
    image = pixels(model,frame)
    network = ViTForImageClassification.from_pretrained(model, torch_dtype=torch.float16,
        attn_implementation="sdpa",local_files_only=True).cuda().eval()
    with torch.inference_mode():
        value = network(pixel_values=image.cuda()).logits
    write(out, dict(image=visible_digest(image), logits=visible_digest(value), top=value.argmax(-1).cpu().tolist(),
                    gpu=torch.cuda.get_device_name(), dtype=str(value.dtype)))


def write(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


class WitnessRunner(FollowupRunner):
    def worker_command(self, cmd, env):
        env.update(DJINN_IDLE_PARK="0", DJINN_PRESSURE_PARK=str(int(self.config["reclaim"])),
                   DJINN_KV_RESTORE_TRACE="1")
        return super().worker_command(cmd,env)


def rpc(runner, kind, request):
    kind_received, data = raw_rpc(runner.port, kind, runner._ser.serialize_request(request))
    if kind_received != kind:
        raise ValueError(f"unexpected protocol reply {kind_received}")
    return runner._ser.deserialize_response(data)


def memory_holder():
    torch.cuda.init()
    probe = torch.empty(1,device="cuda")
    torch.cuda.synchronize()
    allocations = []
    print(json.dumps(dict(ready=True)),flush=True)
    for command in sys.stdin:
        target = int(command)
        allocations.clear()
        torch.cuda.empty_cache()
        free,total = torch.cuda.mem_get_info()
        if not 64*MIB <= target <= free:
            raise RuntimeError(f"requested free memory {target} unavailable, observed {free}")
        remaining = free-target
        while remaining >= 2*MIB:
            size = min(256*MIB, (remaining//(2*MIB))*(2*MIB))
            allocations.append(torch.empty(size,device="cuda",dtype=torch.uint8))
            remaining -= size
        torch.cuda.synchronize()
        measured = torch.cuda.mem_get_info()[0]
        print(json.dumps(dict(target=target, total=total, free_before=free,free_after=measured,
                              held=sum(x.nbytes for x in allocations))),flush=True)


@contextmanager
def pressure_source():
    with subprocess.Popen([sys.executable,"-B","-m","h2.worker_handoff","hold"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            if json.loads(p.stdout.readline()) != {"ready":True}:
                raise RuntimeError("memory holder did not start")
            def set_free(target):
                p.stdin.write(str(target)+"\n")
                p.stdin.flush()
                return json.loads(p.stdout.readline())
            yield set_free
        finally:
            p.stdin.close()
            if p.wait(timeout=30) != 0:
                raise RuntimeError("memory holder failed")


async def exercise(args, runner, ref):
    before = await asyncio.to_thread(rpc,runner,runner._mt.RESOURCE_REPORT,{})
    image = pixels(str(args.model),args.frame)
    assert visible_digest(image) == ref["image"]
    sid = "t00"
    tenant = runner.tenants[sid]
    name = tenant["model"]
    vocab = runner._vocab(name)
    prefix = clamp_ids(context_ids(tenant,vocab),vocab)
    suffix = clamp_ids(unit_ids(tenant,runner.units[sid][0],vocab),vocab)
    expected = next(row for row in map(json.loads,args.llama.open()) if row.get("tenant")==sid and row.get("step")==0)
    fields = ("sha256","shape","dtype")
    chronology = []
    def event(kind, **fields):
        chronology.append(dict(event=kind,ns=time.monotonic_ns(),**fields))
        with (args.output.parent / "public-events.jsonl").open("a") as f:
            f.write(json.dumps(chronology[-1])+"\n")
    async def classify():
        t = time.monotonic_ns()
        result, metrics, status, msg = await runner.exchange(VISION,{"pixel_values":image},
                         dict(session_id="imagenet-application",epoch=1,execution_phase="classify"))
        value = result.get("logits",result.get("output")) if isinstance(result,dict) else result
        proof = visible_digest(value) if status == "success" else None
        event("vision",start_ns=t,status=status,reason=msg,proof=proof,metrics=metrics)
        if status == "success":
            assert proof == ref["logits"]
        return status,metrics,msg
    async def read_prefix():
        t = time.monotonic_ns()
        val, m = await client.read_logits(name,1,suffix)
        full = fingerprint(val,vocab)
        event("llama_read",start_ns=t,proof=full,kv_read=m.get("kv_read"),route=m.get("probe_kv_mode"),
              ticket=(m.get("parked_probe") or {}).get("ticket"))
        assert all(expected[k] == full[k] for k in fields)
        assert m["kv_read"] == dict(worker_epoch=client.worker_epoch,version=1)
    # Keep the two model texts resident before introducing physical pressure.
    assert (await classify())[0] == "success"
    await runner._prefill_prefix(sid,name,prefix)
    client = runner.prefix_clients[sid]
    assert client.version == 1
    event("llama_open",worker_epoch=client.worker_epoch,session=sid,version=1,tokens=len(prefix))
    await read_prefix()
    status, metrics, _ = await classify()
    assert status == "success" and not metrics["pressure_parked"]
    observed = metrics["step_admission"]
    result = None
    if args.mode == "roomy":
        result = "roomy"
    else:
        with pressure_source() as set_free:
            for attempt in range(4):
                # The previous call reports the worker's physical admission demand, including margin.
                # An ordinary allocator trim can satisfy the first request. Refill to the same target.
                target = observed["demand_bytes"] - args.shortfall_mib*MIB
                memory = await asyncio.to_thread(set_free,target)
                event("memory_level", attempt=attempt, **memory)
                status, metrics, message = await classify()
                if status != "success":
                    if metrics.get("error_code") != "RESOURCE_EXHAUSTED":
                        raise RuntimeError((status,metrics,message))
                    result = "refused"
                    break
                if metrics["pressure_parked"]:
                    assert metrics["pressure_parked"] == [sid]
                    result = "parked"
                    break
            else:
                result = "retained_fit"
    report = (await asyncio.to_thread(rpc,runner,runner._mt.RESOURCE_REPORT,{}))["pressure_park"]
    event("pressure_receipt",report=report)
    await read_prefix()
    return dict(mode=args.mode,result=result,chronology=chronology,before=before["pressure_park"],
                after=report,manifest=runner.manifest,shortfall_mib=args.shortfall_mib)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("oracle","on","off","roomy"))
    for name in ("output","model","frame","trace","llama","vision"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--shortfall-mib",type=int,default=192)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.mode == "oracle":
        oracle(args.model,args.frame,args.output)
        return
    runner = WitnessRunner(args.trace,args.output.parent / "unused",dict(source=str(RUNTIME),mode="auto",
        host_pool_gb=3.0,persistent_host_gb=0.25,probe=True,text_cap_gb=18.0,hbm_margin_gb=5.0,
        step_timing=True,launch_thread=False,reclaim=args.mode!="off", capture_return_max_bytes=256*MIB))
    runner.setup()
    try:
        registration = rpc(runner,runner._mt.REGISTER_MODEL,dict(fingerprint=VISION,model_id=str(args.model),
                                         model_class="transformers.models.vit.modeling_vit.ViTForImageClassification"))
        if registration.get("status") != "success":
            raise RuntimeError(registration)
        future = asyncio.run_coroutine_threadsafe(exercise(args,runner,json.loads(args.vision.read_text())),runner.loop)
        result = future.result(540)
        write(args.output,result)
    finally:
        runner.teardown()


if __name__ == "__main__":
    if sys.argv[1:] == ["hold"]:
        memory_holder()
    else:
        main()
