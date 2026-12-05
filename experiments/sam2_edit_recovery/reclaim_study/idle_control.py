"""Discard derived features after each successful state publication in a serial worker."""
import json
import os
from pathlib import Path
import sys

from benchmark_reclaim import main, memory, NativeWorker
from cache_reclaim import CacheGrant, release_cached_features
from reproduce import sha
import torch


if __name__ == "__main__":
    original = NativeWorker.handle
    releases = []

    def handle(worker, request):
        sid = request["session_id"]
        prior_revision = worker.sessions[sid].snapshot.revision if sid in worker.sessions else -1
        reply = original(worker, request)
        if (reply["status"] == "ok" and request["op"] in ("open", "edit", "track")
                and reply["revision"] > prior_revision):
            grant = CacheGrant(worker.incarnation, sid, request["session_epoch"], reply["revision"])
            before = memory()
            status = release_cached_features(worker, grant)
            assert status in ("released", "empty")
            releases.append(dict(user=sid, op=request["op"], revision=grant.revision, status=status,
                                 before=before, after=memory()))
        return reply

    NativeWorker.handle = handle
    main()
    path = Path(sys.argv[sys.argv.index("--out")+1])
    run = json.loads(path.read_text())
    assert run["arm"] == "keep"
    run.update(arm="idle", idle_releases=releases)
    run["source_sha256"][Path(__file__).name] = sha(Path(__file__))
    segments = torch.cuda.memory_snapshot()
    run["allocator_control"] = dict(config=os.environ.get("PYTORCH_CUDA_ALLOC_CONF","default"),
                                    expandable_segments=sum(s["is_expandable"] for s in segments),
                                    total_segments=len(segments))
    path.write_text(json.dumps(run, indent=2)+"\n")
