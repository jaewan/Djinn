"""Two-session preflight probe. All offers enter one serial benchmark dispatcher."""
import argparse
from contextlib import nullcontext
from functools import partial
import gzip
import json
from pathlib import Path
import sys
from time import monotonic_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import benchmark_reclaim as bench
from cache_reclaim import CacheGrant
from djinn.server.session_manager import SessionManager, SessionLeaseInvalid
from reproduce import sha


def reserve_margin(profile, placement):
    """Estimate allocator reservation beyond current live bytes for a fresh track."""
    with gzip.open(profile, "rt") as stream:
        run = json.load(stream)
    assert run["cap_mib"] == 1536 and run["placement"] == placement and run["arm"] == "keep"
    # Exclude receipt replays, whose successful attempts have no model calls.
    samples = [s for r in run["offers"] if r["op"] == "track"
               for s in r["attempts"] if s["result"] == "ok" and s["decoders"]]
    assert len(samples) == 2
    return max(s["peak_reserved"] - s["before"]["live"] for s in samples)


class Broker:
    def __init__(self, manager):
        self.manager = manager
        self.grants = {}
        self.events = []

    def publish(self, worker, sid, epoch, revision):
        previous = self.grants.get(sid)
        if previous and previous[0].epoch == epoch and revision <= previous[0].revision:
            return
        guard = nullcontext
        if self.manager:
            if previous is None:
                self.manager.create_session(session_id=sid, uses_vmu_arena=False)
            self.manager.accept_epoch(sid, epoch)
            guard = self.manager.capture_request_publication_guard(sid)
        self.grants[sid] = CacheGrant(worker.incarnation, sid, epoch, revision), guard

    def close(self, sid, epoch):
        if sid in self.grants:
            if self.manager:
                self.manager.kill_session(sid, expected_epoch=epoch)
            del self.grants[sid]

    def release(self, worker, grant, *, reason="after_oom"):
        begin = monotonic_ns()
        entry = self.grants.get(grant.session_id)
        if not entry or grant != entry[0] or grant.worker_incarnation != worker.incarnation:
            return "stale_grant"
        session = worker.sessions[grant.session_id]
        if not session.execution_lock.acquire(blocking=False):
            return "busy"
        try:
            with session.authority_lock:
                snapshot = session.snapshot
                if snapshot.closed or session.epoch != grant.epoch or snapshot.revision != grant.revision:
                    return "stale_grant"
                # Publish an empty cache under authority. Release tensor references
                # after the framework lock exits; no model or device call under it.
                with entry[1]():
                    cache = snapshot.state["cached_features"]
                    if not cache:
                        return "empty"
                    snapshot.state["cached_features"] = {}
                cache.clear()
        except SessionLeaseInvalid:
            return "stale_grant"
        finally:
            session.execution_lock.release()
        self.events.append(dict(reason=reason, donor=grant.session_id, revision=grant.revision,
                                elapsed_ns=monotonic_ns()-begin))
        return "released"


class PreflightWorker(bench.NativeWorker):
    def __init__(self, *args, broker, proactive, cap, margin, **kwargs):
        super().__init__(*args, **kwargs)
        self.broker, self.proactive = broker, proactive
        self.cap, self.margin = cap, margin

    def handle(self, req):
        reply = super().handle(req)
        if reply["status"] == "ok":
            sid, epoch = req["session_id"], req["session_epoch"]
            if req["op"] == "close":
                self.broker.close(sid, epoch)
            elif req["op"] in ("open", "edit", "track"):
                self.broker.publish(self, sid, epoch, reply["revision"])
            elif req["op"] == "revoke":
                self.broker.publish(self, sid, reply["session_epoch"], reply["revision"])
        return reply

    def _execute_mutation(self, session, snapshot, request, charge):
        # This hook runs only after validation, reply reservation and replay checks.
        if self.proactive and request["op"] == "track" and len(self.broker.grants) == 2:
            if bench.torch.cuda.memory_allocated() + self.margin > self.cap:
                other, = (g for sid, (g, _) in self.broker.grants.items() if sid != request["session_id"])
                self.broker.release(self, other, reason="before_track")
        return super()._execute_mutation(session, snapshot, request, charge)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--control", choices=["reactive", "native", "djinn"], required=True)
    parser.add_argument("--profile", type=Path, required=True)
    opts, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    cap = int(rest[rest.index("--cap-mib")+1]) * bench.MIB
    placement = rest[rest.index("--placement")+1]
    margin = reserve_margin(opts.profile, placement)
    path = Path(rest[rest.index("--out")+1])
    if rest[rest.index("--arm")+1] != "delegated":
        parser.error("use the common delegated retry policy")
    manager = SessionManager(vmu=None, heartbeat_timeout_secs=None) if opts.control == "djinn" else None
    broker = Broker(manager)
    bench.NativeWorker = partial(PreflightWorker, broker=broker, proactive=opts.control != "reactive",
                                 cap=cap, margin=margin)
    bench.release_cached_features = broker.release
    try:
        bench.main()
        assert not broker.grants
        data = json.loads(path.read_text())
        data.update(control=opts.control, margin_bytes=margin, profile_sha256=sha(opts.profile),
                    broker_events=broker.events, source_sha256_preflight=sha(Path(__file__)),
                    manager_stats=dict(manager.stats) if manager else None)
        if manager:
            assert manager.stats["sessions_created"] == manager.stats["sessions_killed"] == 2
        path.write_text(json.dumps(data, indent=2)+"\n")
    finally:
        if manager:
            manager.close()


if __name__ == "__main__":
    main()
