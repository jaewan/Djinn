"""Matched, nonpreemptive two-client SAM reload comparison on one A40."""
import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP))
from benchmark import check_mask
from harness_support import Hooks
from reproduce import DEFAULT_ASSETS, source_identity
from run_comparison import ALICE_INITIAL, ALICE_CORRECTION, BOB_INITIAL, Trial
from serve import Handler, Server, build_predictor_generation, build_worker
import torch

FRAMES = ("tracked_frame_0", "tracked_frame_1")
STEPS = {
    "alice": [("correct", "edit", 1, ALICE_CORRECTION, ("edit_2_preview",)),
              ("track", "track", 2, {"start_frame":0}, FRAMES), ("close", "close", 3, {}, ())],
    "bob": [("open", "open", 0, {"video":"bob"}, ()),
            ("initial", "edit", 0, BOB_INITIAL, ("edit_1_preview",)),
            ("track", "track", 1, {"start_frame":0}, FRAMES), ("close", "close", 2, {}, ())],
}
ARRIVALS = {"early": {"alice":1000, "bob":0}, "late":{"alice":1000, "bob":1500}}


def run_cell(arm, placement, policy, arrival, block, allocator, *, checkpoint=None,
             cap_mib=1000, releases=None, decide=None, workflow_priority=False):
    if not __debug__:
        raise RuntimeError("benchmark verification requires Python assertions")
    releases = dict(ARRIVALS[arrival] if releases is None else releases)
    decision = None
    source = source_identity()
    runner_digest = sha256(Path(__file__).read_bytes()).hexdigest()
    sys.path.insert(0, str(DEFAULT_ASSETS / "sam2"))
    device = "cuda:0"
    assert "A40" in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(cap_mib * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    qual = EXP / "results" / ("qualified_" + placement)
    oracle_bytes = (qual / "oracle.json").read_bytes()
    oracle = json.loads(oracle_bytes)["references"]
    offload = placement == "offloaded"
    options = SimpleNamespace(arm=arm, device=device, assets=DEFAULT_ASSETS, inputs=qual/"inputs",
        model_positions=True, omit_model_positions=arm=="djinn", inline_model_positions=False,
        host_continuations=checkpoint=="cpu",
        offload_video_to_cpu=offload, offload_state_to_cpu=offload, benchmark=True)
    hooks = Hooks("/dev/null", enabled=False)
    worker = build_worker(options, hooks, "arrival")
    server = Server(("127.0.0.1",0), Handler)
    server.worker, server.hooks, server.device = worker, hooks, device
    # The outer serial observer covers allocation for both RPCs and admin work.
    server.benchmark = False
    listener = Thread(target=server.serve_forever, daemon=True)
    listener.start()
    envelope = SimpleNamespace(incarnation="arrival", port=server.server_address[1])
    def call(user, op, name, rev, payload, refs):
        response = Trial.rpc(envelope, Trial.envelope(envelope, op, user, name, rev, payload))
        if response.get("status") != "ok":
            return response
        expected = rev + int(op in ("edit","track"))
        assert response["revision"] == expected
        digests = []
        if refs:
            outputs = response["frames"] if op=="track" else [response]
            assert len(outputs) == len(refs)
            for frame, (out, ref) in enumerate(zip(outputs,refs)):
                digests.append(check_mask(out, oracle[user+"_single"][ref], frame, 2 if user=="alice" else 1))
        return {"status":"ok", "revision":expected, "verified_masks":len(refs), "mask_sha256":digests}

    assert call("alice","open","open",0,{"video":"alice"},())["status"]=="ok"
    assert call("alice","edit","initial",0,ALICE_INITIAL,("edit_1_preview",))["status"]=="ok"
    torch.cuda.synchronize()
    first_scope = worker.generation_status()["current"]
    next_scope = None
    parked = False
    rows = []
    start = monotonic()
    def now():
        return (monotonic()-start)*1000

    def measure(user, op, due, fn):
        begin = now()
        torch.cuda.reset_peak_memory_stats()
        stats = torch.cuda.memory_stats()
        try:
            response = fn()
        except torch.cuda.OutOfMemoryError as exc:
            response = {"status":"error", "code":"allocator_oom", "message":str(exc)}
        finish = now()
        torch.cuda.synchronize()
        end_stats = torch.cuda.memory_stats()
        row = dict(user=user, operation=op, due_ms=due, start_ms=begin, finish_ms=finish,
                   observer_end_ms=now(), oom_count=end_stats["num_ooms"]-stats["num_ooms"],
                   allocation_retries=end_stats["num_alloc_retries"]-stats["num_alloc_retries"],
                   peak_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved(),
                   **response)
        if checkpoint is not None:
            inventory = worker.store.resource_inventory()
            assert inventory["complete"]
            devices = {x["device"].split(":")[0] for x in inventory["storages"]}
            assert devices <= ({"cpu"} if checkpoint=="cpu" else {"cuda"})
            row["checkpoint_bytes"] = sum(x["physical_bytes"] for x in inventory["storages"])
            row["checkpoint_devices"] = sorted(devices)
        rows.append(row)
        if row["status"] != "ok" and "out of memory" not in str(row.get("message","")).lower():
            raise RuntimeError(f"unexpected non-capacity failure: {row}")
        return row

    # Ready times are absolute releases relative to Alice's first verified edit.
    # Following steps arrive as soon as the client's preceding response is checked.
    ready = dict(releases)
    index = {"alice":0, "bob":0}
    revisions = {"alice":1, "bob":0}
    opened = {"alice"}
    waiting = set()
    attempted = set()
    done = set()
    deferred = set()
    while True:
        eligible = [u for u in STEPS if u not in done | waiting]
        if policy == "drain" and "alice" not in done and "bob" in eligible:
            eligible.remove("bob")
            deferred.add("bob")
        if not eligible:
            break
        selected_at = now()
        arrived = [u for u in eligible if ready[u] <= selected_at] if workflow_priority else []
        if arrived:
            # Equal relative deadlines. The earliest released unfinished workflow
            # has the earliest absolute deadline. Close is off the scored path.
            user = min(arrived, key=lambda u: (STEPS[u][index[u]][1] == "close", releases[u]))
        else:
            user = min(eligible, key=ready.get)
        due = ready[user]
        if now() < due:
            sleep(max(0, (due-now())/1000))
        if decide is not None and user == "bob" and decision is None:
            # The driver owns future releases. The admission rule receives only
            # the budget, session liveness and whether Alice can be served now.
            dispatch_ms = now()
            live = "alice" in opened
            available = live and "alice" not in waiting and ready["alice"] <= dispatch_ms
            policy = decide(cap_mib, live, available)
            if policy not in ("hold", "drain"):
                raise ValueError(f"invalid online decision {policy}")
            decision = dict(at_ms=dispatch_ms, after_offers=len(rows), cap_mib=cap_mib,
                            alice_live=live, alice_ready=available, action=policy)
            if policy == "drain" and live:
                continue
        label, op, base, payload, refs = STEPS[user][index[user]]
        key = (user, label)
        failure = None
        if user == "bob" and label == "open" and next_scope is None:
            if policy in ("park","park-drop") and "alice" in opened and not parked and STEPS["alice"][index["alice"]][1] != "close":
                def park():
                    if arm == "native":
                        moved = worker.park_session("alice", 1, revisions["alice"], discard_features=policy=="park-drop")
                    else:
                        transfer = worker.store.park_session("alice")
                        if transfer["failed_states"]:
                            raise RuntimeError(str(transfer))
                        moved = transfer["moved_bytes"]
                    return {"status":"ok","moved_bytes":moved}
                failure = measure(user, "park_alice", due, park)
                parked = failure["status"] == "ok"
            if failure is None or failure["status"] == "ok":
                def reload():
                    nonlocal next_scope
                    next_scope = worker.reload_predictor(lambda: build_predictor_generation(options, hooks))
                    assert next_scope != first_scope
                    return {"status":"ok"}
                failure = measure(user, "reload", due, reload)
        if user == "alice" and parked and arm == "djinn":
            def restore():
                result = worker.store.restore_session("alice")
                if result["failed_states"]:
                    return {"status":"error","code":"restore_failed","message":str(result["failures"])}
                return {"status":"ok","moved_bytes":result["moved_bytes"]}
            failure = measure(user, "restore_alice", due, restore)
            parked = failure["status"] != "ok"
        if failure is None or failure["status"] == "ok":
            result = measure(user, label, due, lambda: call(user, op, label, base, payload, refs))
            result["retry"] = key in attempted
            result["session_generation"] = worker.generation_status()["session_generations"].get(user)
            if user == "alice" and result["status"] == "ok":
                parked = False
        else:
            result = dict(user=user, operation=label, due_ms=due, status="blocked_by_admin",
                          finish_ms=now(), retry=key in attempted)
            rows.append(result)
        if workflow_priority:
            result["selected_ms"] = selected_at
        if result["status"] != "ok":
            # Retry the same identity once, after the peer releases memory at close.
            already_tried = key in attempted
            attempted.add(key)
            waiting.add(user)
            if already_tried or len(done):
                done.add(user)
            continue
        revisions[user] = result["revision"]
        if op=="open":
            opened.add(user)
            assert worker.generation_status()["session_generations"][user] == next_scope
        if "alice" in opened and not (op=="close" and user=="alice"):
            assert worker.generation_status()["session_generations"]["alice"] == first_scope
        if op=="close":
            opened.remove(user)
            done.add(user)
            waiting.discard("bob" if user=="alice" else "alice")
        index[user] += 1
        ready[user] = result["finish_ms"]

    for user, steps in STEPS.items():
        for label, _, _, _, _ in steps[index[user]:]:
            if (user, label) not in attempted:
                rows.append(dict(user=user, operation=label, status="missing_predecessor"))
    for user in sorted(opened):
        result = call(user, "close", "cleanup", revisions[user], {}, ())
        assert result["status"] == "ok"
    server.shutdown()
    server.server_close()
    listener.join()
    assert not worker.generation_status()["session_generations"]
    ok = {(r["user"],r["operation"]):r["finish_ms"] for r in rows if r["status"]=="ok"}
    both = all((u,"track") in ok for u in STEPS)
    segments = torch.cuda.memory_snapshot()
    expandable = sum(segment["is_expandable"] for segment in segments)
    assert segments and bool(expandable) == (allocator == "expandable")
    receipt = dict(schema_version=2, checkpoint=checkpoint, source_sha256=source["source_sha256"], runner_sha256=runner_digest,
                allocator=allocator, total_segments=len(segments), expandable_segments=expandable,
                arm=arm, placement=placement, policy=policy, arrival=arrival, block=block, cap_mib=cap_mib,
                gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), oracle_sha256=sha256(oracle_bytes).hexdigest(),
                generation_ids=[first_scope,next_scope], releases_ms=releases,
                bob_preview_ms=(ok["bob","initial"]-releases["bob"]) if ("bob","initial") in ok else None,
                alice_correction_ms=(ok["alice","correct"]-releases["alice"]) if ("alice","correct") in ok else None,
                joint_finish_ms=max(ok[u,"track"] for u in STEPS) if both else None,
                drain_wait_ms=max(0, ok.get(("alice","close"),0)-releases["bob"]) if deferred else 0,
                cleanup_sessions=sorted(opened), offers=rows)
    if decide is not None:
        assert decision is not None
        receipt["decision"] = decision
    return receipt


def schedule():
    cases = []
    for block in (1,2):
        for placement in ("resident","offloaded"):
            for arrival in ("early","late"):
                for policy in ("hold","park","drain"):
                    for arm in ("native","djinn"):
                        cases.append([arm,placement,policy,arrival,block])
    # Reverse the whole second block, including adjacent worker order.
    base = cases[:24] + list(reversed(cases[24:]))
    # Alternate the order of the two native park implementations between blocks.
    result = []
    for case in base:
        arm, placement, policy, arrival, block = case
        if arm == "native" and policy == "park":
            drop = [arm,placement,"park-drop",arrival,block]
            result.extend([case,drop] if block == 1 else [drop,case])
        else:
            result.append(case)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cell", nargs=5)
    parser.add_argument("--allocator", choices=("default","expandable","paired"), default="default")
    args = parser.parse_args()
    if args.cell:
        arm, placement, policy, arrival, block = args.cell
        result = run_cell(arm, placement, policy, arrival, int(block), args.allocator)
        with args.out.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        os.environ.update(CUDA_VISIBLE_DEVICES="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
                          DJINN_IMPORT_MODE="managed", TQDM_DISABLE="1", PYTHONHASHSEED="0")
        for var in ("CUDA_LAUNCH_BLOCKING","PYTORCH_ALLOC_CONF","PYTORCH_CUDA_ALLOC_CONF"):
            os.environ.pop(var, None)
        modes = ("default","expandable") if args.allocator == "paired" else (args.allocator,)
        destinations = {}
        for mode in modes:
            folder = args.out if len(modes)==1 else args.out/mode
            folder.mkdir(exist_ok=True)
            destinations[mode] = folder
            manifest = dict(schema_version=2, allocator=mode, schedule=schedule(), source=source_identity(),
                            runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
            (folder/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        for case in schedule():
            key = "-".join(map(str,case))
            for mode in modes if case[-1]==1 else reversed(modes):
                env = os.environ.copy()
                if mode=="expandable":
                    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                with ExitStack() as locks:
                    for name in ("host-performance","gpu0"):
                        path = Path("/tmp/djinn-resource-locks") / (name+".lock")
                        path.parent.mkdir(exist_ok=True)
                        lock = locks.enter_context(path.open("a"))
                        fcntl.flock(lock, fcntl.LOCK_EX)
                    print(mode, key, flush=True)
                    subprocess.run([sys.executable,"-B",__file__,str(destinations[mode]/(key+".json")),
                                    "--allocator",mode,"--cell",*map(str,case)],env=env,check=True)
