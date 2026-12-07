"""Replay the online choices and exhaustive oracle under one frozen cost model."""

from dataclasses import replace

from experiments.sam_llama_placement.policy import Cut, Offer, choose, optimum


def replay(cut, offers, *, joint, notice_ns, deadline_notice=True):
    pending = {offer.name: offer for offer in offers}
    moves = 0
    on_time = 0
    notice_used = notice_ns is None
    while pending:
        notice = not notice_used and notice_ns <= cut.now_ns
        decode = pending.get("decode")
        plan = choose(cut, pending.values(), joint=joint, notice=notice,
                      upcoming_decode=decode if joint else None, deadline_notice=deadline_notice)
        if notice:
            notice_used = True
        if not plan.steps:
            future = [offer.ready_ns for offer in pending.values() if offer.ready_ns > cut.now_ns]
            if not notice_used:
                future.append(notice_ns)
            if not future:
                break
            cut = replace(cut, now_ns=min(future))
            continue
        step = plan.steps[0]
        if step == "release":
            cut = replace(cut, now_ns=cut.now_ns + cut.release_ns, resident=False,
                          free=cut.free + cut.reclaimable)
        elif step == "restore":
            cut = replace(cut, now_ns=cut.now_ns + cut.restore_ns, resident=True,
                          free=cut.free - cut.restore_bytes)
        else:
            offer = pending.pop(step)
            now = cut.now_ns + offer.duration_ns
            on_time += now <= offer.deadline_ns
            cut = replace(cut, now_ns=now, committed=cut.committed | {step}, free=cut.free - offer.growth)
            continue
        moves += 1
        if moves > 2 * len(offers):
            raise ValueError("modeled placement decisions did not make progress")
    return on_time


def compare(trial, pattern, config):
    # These are the two qualified adapter demand vectors used by timed blocks.
    mib = 1 << 20
    prediction = trial["offer_duration_predictions"]
    offers = []
    profile = config.get("execution_profile", {})
    layout = profile.get("llama_kv_layout", "dense")
    dense = 64 * mib + 128 * 1024
    if layout not in ("dense", "spare") or trial.get("llama_kv_layout", "dense") != layout:
        raise ValueError("trial KV layout differs from the frozen profile")
    destination = trial.get("decode_kv_destination_bytes", dense if layout == "dense" else None)
    if type(destination) is not int or destination not in ((dense,) if layout == "dense" else (0, dense)):
        raise ValueError("missing or invalid decode KV destination")
    growth = destination if layout == "spare" else 128 * 1024
    decode_bytes = profile.get("decode_workspace_bytes", 768 * mib) + destination
    for name, demand in (("edit", 480 * mib), ("track", 480 * mib), ("decode", decode_bytes)):
        decode = name == "decode"
        ready = pattern["llama_ns" if decode else "sam_ns"]
        offers.append(Offer(name, ready, ready + config["deadlines_ns"][name], prediction[name], demand,
                            growth=growth if decode else 0,
                            requires=frozenset({"edit"}) if name == "track" else frozenset()))
    margin = next(event["admission"]["margin_bytes"] for event in trial["actions"]
                  if "margin_bytes" in event.get("admission", {}))
    free = max(0, trial["initial_memory"]["driver_free"] - margin)
    # Older manifests used the original zero-grant model and did not record this cut.
    grants = trial.get("initial_grants_bytes", 0 if config.get("schema") != "sam-llama-placement/2" else None)
    if type(grants) is not int or grants < 0:
        raise ValueError("missing or invalid initial grant bytes")
    cut = Cut(0, free, True, config["release_bytes"], 320 * mib,
              prediction["release"], prediction["restore"], grants=grants)
    exhaustive = optimum(cut, offers, notice_ns=pattern["notice_ns"])
    online = replay(cut, offers, joint=trial["arm"].endswith("-joint"), notice_ns=pattern["notice_ns"],
                    deadline_notice=profile.get("deadline_notice", False))
    return {"online_on_time": online, "exhaustive_on_time": exhaustive.on_time,
            "exhaustive_order": exhaustive.steps, "missed_modeled_offers": max(0, exhaustive.on_time - online)}
