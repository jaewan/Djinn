"""Compare native parked/restored masks and full logits with same-device isolated SAM."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from run import (ALICE_CORRECTION, ALICE_INITIAL, BOB_INITIAL, DEFAULT_ASSETS, EXP, FRAMES,
                 Hooks, Trial, build_predictor_generation, build_worker, check_mask, torch)


def qualify(out, placement, drop, host_checkpoint=False):
    sys.path.insert(0,str(DEFAULT_ASSETS/"sam2"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert "A40" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(1536*2**20/torch.cuda.get_device_properties(0).total_memory)
    base = EXP/"results"/("qualified_"+placement)
    oracle = json.loads((base/"oracle.json").read_text())["references"]
    out.mkdir(parents=True, exist_ok=False)
    hooks = Hooks(out/"events.jsonl")
    offload = placement=="offloaded"
    args = SimpleNamespace(arm="djinn" if host_checkpoint else "native", host_continuations=host_checkpoint, device="cuda:0", assets=DEFAULT_ASSETS, inputs=base/"inputs",
                           model_positions=True, omit_model_positions=host_checkpoint, inline_model_positions=False,
                           benchmark=False, offload_video_to_cpu=offload, offload_state_to_cpu=offload)
    worker = build_worker(args, hooks, "qual")
    envelope = SimpleNamespace(incarnation="qual")
    checked = []
    def offer(user, op, label, rev, payload, refs=()):
        request = Trial.envelope(envelope, op, user, label, rev, payload, offer_id=user+"-"+label)
        response = worker.handle(request)
        assert response["status"]=="ok" and response["revision"]==rev+int(op in ("edit","track")), response.get("message")
        if refs:
            outputs = response["frames"] if op=="track" else [response]
            events = [json.loads(line) for line in hooks.log_path.read_text().splitlines()]
            logits = [e for e in events if e["event"]=="logits" and e["offer_id"]==request["offer_id"]]
            assert len(logits)==len(outputs)==len(refs)
            for frame, (mask, log, ref) in enumerate(zip(outputs,logits,refs)):
                target = oracle[user+"_single"][ref]
                check_mask(mask,target,frame,2 if user=="alice" else 1)
                assert log["logit_sha256"]==target["logit_sha256"]
                checked.append([user,ref,log["logit_sha256"]])

    offer("alice","open","open",0,{"video":"alice"})
    offer("alice","edit","initial",0,ALICE_INITIAL,("edit_1_preview",))
    if host_checkpoint:
        inventory = worker.store.resource_inventory()
        assert inventory["complete"] and inventory["storages"]
        assert all(r["device"] == "cpu" for r in inventory["storages"])
        moved = 0
    else:
        moved = worker.park_session("alice",1,1,discard_features=drop)
    first = worker.generation_status()["current"]
    second = worker.reload_predictor(lambda: build_predictor_generation(args,hooks))
    offer("bob","open","open",0,{"video":"bob"})
    assert worker.generation_status()["session_generations"]=={"alice":first,"bob":second}
    offer("bob","edit","initial",0,BOB_INITIAL,("edit_1_preview",))
    offer("bob","track","track",1,{"start_frame":0},FRAMES)
    offer("alice","edit","correction",1,ALICE_CORRECTION,("edit_2_preview",))
    offer("alice","track","track",2,{"start_frame":0},FRAMES)
    offer("alice","close","close",3,{})
    offer("bob","close","close",2,{})
    assert not worker.generation_status()["session_generations"]
    (out/"audit.json").write_text(json.dumps(dict(passed=True,cap_mib=1536,placement=placement,
        host_continuations=host_checkpoint, discard_features=drop, moved_bytes=moved, checked=checked),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("placement",choices=("resident","offloaded"))
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--discard",action="store_true")
    mode.add_argument("--host-continuations",action="store_true")
    args=parser.parse_args()
    with ExitStack() as locks:
        for name in ("host-performance","gpu0"):
            lock=locks.enter_context(open("/tmp/djinn-resource-locks/"+name+".lock","a"))
            fcntl.flock(lock,fcntl.LOCK_EX)
        qualify(args.out,args.placement,args.discard,args.host_continuations)
