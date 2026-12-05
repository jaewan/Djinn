"""Check exact full logits across A -> B -> A on one physical A40 predictor slot."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[4])]
from run import (ALICE_CORRECTION, ALICE_INITIAL, BOB_INITIAL, DEFAULT_ASSETS, EXP,
                 Hooks, Trial, build_worker, check_mask, source_identity, torch)
from slot_oracles import CHECKPOINT


def configure(cap):
    if not __debug__ or "A40" not in torch.cuda.get_device_name():
        raise RuntimeError("requires an A40 and assertions")
    sys.path.insert(0, str(DEFAULT_ASSETS/"sam2"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)


def worker_options(arm):
    return SimpleNamespace(arm=arm, assets=DEFAULT_ASSETS, device="cuda:0",
                           inputs=EXP/"results/qualified_resident/inputs", benchmark=True,
                           model_positions=True, omit_model_positions=True, inline_model_positions=False,
                           offload_video_to_cpu=False, offload_state_to_cpu=False, host_continuations=arm=="djinn")


def cpu_weights(path):
    return torch.load(path, weights_only=True, map_location="cpu")["model"]


def run(assets, output, arm, interrupt=False):
    configure(860)
    refs_bytes = (assets/"oracle.json").read_bytes()
    refs = json.loads(refs_bytes)
    assert refs["checkpoints"] == [sha256(p.read_bytes()).hexdigest() for p in (CHECKPOINT, assets/"changed.pt")]
    hooks = Hooks(output.with_suffix(".trace.jsonl"))
    worker = build_worker(worker_options(arm), hooks, "slot-qualification")
    gens = worker.generations
    gens.enable_single_slot(cpu_weights(CHECKPOINT))
    scope_a = gens.status()["current"]
    scopes = []
    offers = []
    client = SimpleNamespace(incarnation="slot-qualification")
    def rpc(user, label, op, revision, payload, expected=()):
        at = monotonic()
        req = Trial.envelope(client,op,user,label,revision,payload,offer_id=label+"-"+user)
        answer = worker.handle(req)
        assert answer["status"] == "ok", {"offer": label, "reply": answer}
        assert answer["revision"] == revision + int(op in ("edit","track"))
        if expected:
            results = answer["frames"] if op=="track" else [answer]
            assert len(results) == len(expected)
            masks = [check_mask(v, ref, i, 2 if user=="alice" else 1)
                     for i,(v,ref) in enumerate(zip(results,expected))]
        else:
            masks = []
        offers.append(dict(user=user,label=label,elapsed_ms=(monotonic()-at)*1000,masks=masks,
                           revision=answer["revision"],scope=gens.status()["session_generations"].get(user)))
        if op in ("open","edit","track"):
            assert gens._resident == (scope_a if user=="alice" else scope_b)
            scopes.append(gens._resident)
        return req,answer
    a,b = refs["old"]["alice"],refs["new"]["bob"]
    rpc("alice","open","open",0,{"video":"alice"})
    rpc("alice","initial","edit",0,ALICE_INITIAL,[a["edit_1_preview"]])
    scope_b=gens.stage_slot_weights(cpu_weights(assets/"changed.pt"))
    assert scope_b != scope_a and gens.status()["current"] == scope_a
    gens.finish_preparation(scope_b,publish=True)
    rpc("bob","open","open",0,{"video":"bob"})
    rpc("bob","initial","edit",0,BOB_INITIAL,[b["edit_1_preview"]])
    rpc("bob","track","track",1,{"start_frame":0},[b[f"tracked_frame_{i}"] for i in range(2)])
    assert gens.status()["session_generations"] == {"alice":scope_a,"bob":scope_b}
    if interrupt:
        assert arm == "djinn"
        upload = gens._upload_weights

        def partial_upload(weights):
            target = next(iter(gens._slot_targets.values()))
            target.copy_(weights[0], non_blocking=True)
            raise RuntimeError("injected partial GPU upload")

        gens._upload_weights = partial_upload
        failed = Trial.envelope(client,"edit","alice","correct",1,ALICE_CORRECTION,offer_id="partial")
        try:
            reply = worker.handle(failed)
            assert reply["status"]=="error" and gens._resident is None and not gens._quarantined
        finally:
            gens._upload_weights = upload
    rpc("alice","correct","edit",1,ALICE_CORRECTION,[a["edit_2_preview"]])
    req,answer=rpc("alice","track","track",2,{"start_frame":0},[a[f"tracked_frame_{i}"] for i in range(2)])
    rpc("alice","close","close",3,{})
    if arm=="djinn":
        assert worker.handle(dict(req,offer_id="replay-track-after-close")) == answer
    rpc("bob","close","close",2,{})
    torch.cuda.synchronize()
    assert not gens.status()["session_generations"] and scopes == [scope_a]*2 + [scope_b]*3 + [scope_a]*2
    expected=[a["edit_1_preview"],b["edit_1_preview"],*[b[f"tracked_frame_{i}"] for i in range(2)],
              a["edit_2_preview"],*[a[f"tracked_frame_{i}"] for i in range(2)]]
    events=[json.loads(x) for x in output.with_suffix(".trace.jsonl").read_text().splitlines()]
    hashes=[x["logit_sha256"] for x in events if x["event"]=="logits"]
    assert hashes == [v["logit_sha256"] for v in expected]
    assert sum(e["event"] == "commit" and e.get("attempt") == "correct" for e in events) == 1
    stats=torch.cuda.memory_stats()
    assert stats["num_ooms"]==0 and stats["reserved_bytes.all.peak"]<=860*2**20
    assert any(x["is_expandable"] for x in torch.cuda.memory_snapshot())
    return dict(gpu=torch.cuda.get_device_name(), cap_mib=860, arm=arm, oracle_sha256=sha256(refs_bytes).hexdigest(),
                interrupted_upload=interrupt, old=scope_a, new=scope_b, offers=offers, full_logit_sha256=hashes, ooms=stats["num_ooms"],
                peak_allocated_mib=stats["allocated_bytes.all.peak"]/2**20,
                peak_reserved_mib=stats["reserved_bytes.all.peak"]/2**20, source=source_identity()["source_sha256"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("assets",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--arm",choices=("djinn","native"),default="djinn")
    ap.add_argument("--interrupt",action="store_true")
    args=ap.parse_args()
    result=run(args.assets,args.output,args.arm,args.interrupt)
    with args.output.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
