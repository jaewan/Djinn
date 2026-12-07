"""Exercise the held-out adapter under real owner, storage, and CUDA fences."""

import asyncio
import json

from djinn.backend.runtime.host_memory import get_host_memory_budget
from djinn.server.gpu_reservation import get_gpu_reservation_controller
from experiments.backing_actions.contract import Placement, StaleBacking
from experiments.backing_actions.gallery import Gallery, gallery_inputs, load_encoder
from experiments.backing_actions.study import gallery_oracle, parse_args, QUERIES
from experiments.llama_phase_placement.qualify import GIB
from experiments.sam_llama_placement.campaign import settle
from experiments.sam_llama_placement.device_owner import DeviceOwner
from experiments.sam_llama_placement.qualify import configure, memory


async def stale(call):
    try:
        await call
    except StaleBacking:
        return
    raise AssertionError("stale action succeeded")


async def run(args):
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    config = json.loads(args.manifest.read_text())
    raw, _ = gallery_inputs(args.gallery, config["gallery_frames"])
    encoder = load_encoder(args.weights)
    expected = gallery_oracle(encoder, raw)
    settle()
    result = {"oracle": {key: {"sha256": value[0], "top": value[1]} for key, value in expected.items()}}
    for native in (False, True):
        host = get_host_memory_budget()
        events = []
        owner = DeviceOwner(get_gpu_reservation_controller(), host,
                            lambda event, **data: events.append(dict(event=event, **data)), memory=lambda _: settle())
        gallery = Gallery(encoder, raw, owner, host, {k: v * 1_000_000 for k, v in config["gallery_move_ms"].items()},
                          native=native)
        placement = Placement(memory, lambda: host.limit_bytes - host.snapshot()["reserved_bytes"])
        await gallery.seed()
        placement.enroll(gallery)
        assert placement.backing(gallery.name).holders == 2
        cold = next(move for move in gallery.moves() if move.destination == "absent")
        started, release = asyncio.Event(), asyncio.Event()
        old_fence = owner.fence

        async def gated(launch, device):
            started.set()
            await release.wait()
            return await old_fence(launch, device)

        async def query(index, *, version, attempt=None, region=None):
            name, sid, normal_region, exemplar = QUERIES[index]
            response = await gallery.offer(sid, version, attempt or name, region or normal_region, exemplar)
            assert (response["sha256"], response["top"]) == expected[name]
            return response

        owner.fence = gated
        reader = asyncio.create_task(query(0, version=0))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert placement.backing(gallery.name).borrowers == 1 and not gallery.moves()
            await stale(placement.apply(cold))
        finally:
            release.set()
            await reader
            owner.fence = old_fence
        park = next(move for move in gallery.moves() if move.destination == "cpu")
        parked = await placement.apply(park)
        assert parked["allocated_delta"] == gallery.bytes and host.snapshot()["reserved_bytes"] == gallery.bytes
        await stale(placement.apply(cold))
        await placement.apply(next(iter(gallery.moves())))
        assert host.snapshot()["reserved_bytes"] == 0
        await query(1, version=0)
        first = await query(2, version=0)
        first["top"].clear()
        assert (await query(2, version=0))["revision"] == 1
        await stale(query(2, version=0, region=(1, 1, 5)))
        await stale(query(2, version=0, attempt="new-at-old-revision"))
        await placement.apply(next(move for move in gallery.moves() if move.destination == "absent"))
        await placement.apply(next(iter(gallery.moves())))
        assert (await query(3, version=1))["revision"] == 1
        assert [row["version"] for row in events if row["event"] == "publication"] == [1]
        gallery.close()
        assert host.snapshot()["reserved_bytes"] == 0
        result["native" if native else "djinn"] = {"moves": placement.receipts, "publications": [1], "host_after": 0}
        settle()
    return result


if __name__ == "__main__":
    args = parse_args()
    with args.output.open("x") as stream:
        json.dump(asyncio.run(run(args)), stream, indent=2)
        stream.write("\n")
