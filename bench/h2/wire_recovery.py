"""Reproduce the original absent, unversioned capture on a real V1 worker, then read the exact original KV."""
import asyncio
import json
import os
from pathlib import Path

import torch

from runners.h2_followup import FollowupRunner, fingerprint
from workload.trace import context_ids, unit_ids

from h2.paths import BASE, RUNTIME


async def probe(r):
    tid="t00"
    ten=r.tenants[tid]
    model=ten["model"]
    vocab=r._vocab(model)
    row=r.units[tid][0]
    new=unit_ids(ten,row,vocab)
    await r._prefill_prefix(tid,model,context_ids(ten,vocab))
    client=r.prefix_clients[tid]
    version=client.version
    missing="t00-clean-0"
    # The frozen workload sent an unversioned stored patch after losing the clean step.
    d=dict(module="model.layers.0",state_id=missing,session_id=tid,positions=list(range(len(new))))
    meta=dict(session_id=tid,epoch=1,execution_phase="prefill",logits_reduction="last_token",
              kv_probe=True,activation_directives={"patch":[d]})
    out,info,status,message=await r.exchange(model,{"input_ids":torch.tensor([new])},meta)
    if status!="error" or info.get("error_code")!="STATE_NOT_FOUND" or out is not None:
        raise ValueError(f"unexpected failed response: {status}, {message}, {info}")
    logits,metrics=await client.read_logits(model,version,new)
    value=fingerprint(logits,vocab)
    expected=next(x for x in (json.loads(l) for l in (BASE/"oracle/n2_qual.jsonl").open())
                  if x.get("tenant")==tid and x.get("step")==0)
    if version!=1 or client.version!=version or not all(value[k]==expected[k] for k in value):
        raise ValueError("failed patch changed the original visible prefix")
    return dict(status="verified",session_id=tid,missing_state=missing,wire_error=info["error_code"],error_message=message,
                version_before=version,version_after=client.version,read_authority=metrics["kv_read"],visible=value,
                expected_sha256=expected["sha256"])


def main():
    if os.environ.get("NSWEEP_LOCKED")!="1":
        raise RuntimeError("run inside the exclusive H2 window")
    target=BASE/"missing-state-wire"
    target.mkdir()
    runner=FollowupRunner(BASE/"traces/n2_qual.jsonl",target/"unused",dict(source=str(RUNTIME),mode="observe",
        budget_bytes=24<<30,host_pool_gb=40.,probe=True,text_cap_gb=15.05,hbm_margin_gb=1.,capture_return_max_bytes=256<<20))
    runner.setup()
    try:
        result=asyncio.run_coroutine_threadsafe(probe(runner),runner.loop).result(180)
        (target/"verified.json").write_text(json.dumps(result,indent=2)+"\n")
    finally:
        runner.teardown()


if __name__=="__main__":
    main()
