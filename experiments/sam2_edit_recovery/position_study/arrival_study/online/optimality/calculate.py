"""Score the two fixed-action receipts and solve each serial request-order instance exactly."""
from itertools import combinations, product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent / "campaign"
DEADLINE = 1500
CHAINS = {"A": ("correct", "track", "close"), "B": ("open", "initial", "track", "close")}
USERS = {"A": "alice", "B": "bob"}
DRAIN = "AAABBBB"


def orders():
    for slots in combinations(range(7), 3):
        yield "".join("A" if i in slots else "B" for i in range(7))


def costs(data):
    times = {(r["user"], r["operation"]): r["observer_end_ms"] - r["start_ms"]
             for r in data["offers"] if r["status"] == "ok"}
    return {u: [times[USERS[u], op] + (times["bob","reload"] if u == "B" and op == "open" else 0)
                for op in chain] for u, chain in CHAINS.items()}


def replay(order, releases, service):
    t = 0
    progress = {"A":0, "B":0}
    latency = {}
    for u in order:
        at = progress[u]
        t = max(t, releases[USERS[u]]) + service[u][at]
        if CHAINS[u][at] == "track":
            latency[u] = t - releases[USERS[u]]
        progress[u] += 1
    return dict(order=order, worst_ms=max(latency.values()), alice_ms=latency["A"], bob_ms=latency["B"])


def solve(arm, pattern, cap, block):
    def read(rule):
        return json.loads((CAMPAIGN / f"{pattern}-{cap}-{rule}-{arm}-{block}.json").read_text())
    hold, drain = read("hold"), read("drain")
    release = hold["releases_ms"]
    assert release == drain["releases_ms"]
    def measured(d):
        lags = [r["finish_ms"] - release[r["user"]] for r in d["offers"]
                if r["operation"] == "track" and r["status"] == "ok"]
        return max(lags) if len(lags) == 2 else None
    fixed = [measured(d) for d in (hold, drain)]
    # 860 MiB overlap failed in all fixed hold receipts. Restrict this model
    # to the demonstrated close-before-reload path there.
    assert (fixed[0] is not None) == (cap == 1050) and fixed[1] is not None
    alone = costs(drain)
    permitted = [replay(DRAIN, release, alone)]
    envelope = None
    same_order = {}
    warm = None
    if cap == 1050:
        overlap = costs(hold)
        permitted += [replay(order, release, overlap) for order in orders() if order != DRAIN]
        chain_work = [sum(services[:-1]) for services in overlap.values()]
        envelope = max(*chain_work, sum(chain_work)-abs(release["alice"]-release["bob"]))
        # Conditional best case: independent admin work has already made the new
        # generation available. Keep both model generations and every RPC cost.
        preloaded = {u: values.copy() for u, values in overlap.items()}
        reload = next(r for r in hold["offers"] if r["operation"] == "reload")
        preloaded["B"][0] -= reload["observer_end_ms"] - reload["start_ms"]
        warm = min((replay(order,release,preloaded) for order in orders()), key=lambda v:v["worst_ms"])
        actual_order = "".join(r["user"][0].upper() for r in hold["offers"] if r["operation"]!="reload")
        same_order = dict(order=actual_order, predicted=replay(actual_order, release, overlap)["worst_ms"],
                          measured=fixed[0], work_ms=sum(chain_work), chain_ms=chain_work)
    best = min(permitted, key=lambda v: v["worst_ms"])
    return dict(arm=arm, pattern=pattern, cap=cap, block=block, releases=release,
                fixed_action_max_ms=fixed, fixed_oracle_win=min(x for x in fixed if x is not None)<=DEADLINE,
                best=best, hypothetical_preloaded=warm, overlap_lower_bound_ms=envelope, hold_replay=same_order,
                drain_replay=replay(DRAIN,release,alone), order_count=len(permitted))


if __name__ == "__main__":
    result = [solve(a,p,c,b) for a,p,c,b in product(("native","djinn"),
              ("resuming","short_idle","long_idle"),(860,1050),(1,2))]
    print(json.dumps(result, indent=2))
