from contextlib import contextmanager
import itertools
from types import SimpleNamespace
import weakref

import pytest

from djinn.server.gpu_reservation import GpuReservationRejected
from djinn.server.kv_placement_policy import ParkDemand, admit_cold_opening, rank_victims, recoverable_bytes
from djinn.server.public_prefix import borrow_parked_opening, protect_opening


def test_rank_matches_each_post_park_admission_invariant():
    turns = {"alice": (35, 40), "carol": (35, 14), "dave": (72, 5), "bob": (100, 3)}
    for after, all_turns, own in itertools.product((True, False), (True, False), (None, (87, 22))):
        demand = ParkDemand.snapshot(99, 106, 31, turns, "bob", own, after, all_turns)
        for sid, released in (("alice", 0), ("carol", 21), ("dave", 30), ("unreserved", 15)):
            others = [v for k,v in turns.items() if k not in (sid,"bob")]
            if own:
                others.append(own)
            all_costs = [v for k,v in turns.items() if k != sid]
            def headroom(costs):
                return max(t for t,g in costs) + sum(g for t,g in costs)
            predicted = max(106, 31 + max(headroom(others) if after else 0,headroom(all_costs) if all_turns else 0))
            assert demand.remaining(sid,released) == max(0,predicted-99-released)


def test_selects_single_sufficient_victim_or_discharges_a_binding_promise():
    public = SimpleNamespace(owners=2, pending=0, size=128)
    sessions = dict(a=SimpleNamespace(public_opening=public,bytes_used=128),
                    b=SimpleNamespace(public_opening=public,bytes_used=128),
                    c=SimpleNamespace(bytes_used=96))
    lru = [(0,"a"),(1,"b"),(2,"c")]
    demand = ParkDemand.snapshot(8,100,0,{}, "new",None,False,False)
    assert rank_victims(lru,sessions,demand,4)[0][1]=="c"
    demand = ParkDemand.snapshot(100,10,80,{"a":(0,150)}, "new",None,True,False)
    assert rank_victims(lru,sessions,demand,4)[0][1]=="a"
    public.owners, public.pending = 1,1
    assert recoverable_bytes(sessions["b"])==0
    public.pending=0
    assert recoverable_bytes(sessions["b"])==128


@pytest.mark.asyncio
async def test_borrow_needs_exact_ticket_and_live_resident_and_releases_pending():
    class Opening:
        owners, pending = 1,0
    source = Opening()
    sess = SimpleNamespace(parked_opening=("one",weakref.ref(source)),park_ticket="two")
    async with borrow_parked_opening(sess) as alias:
        assert alias is None
    sess.park_ticket="one"
    with pytest.raises(ValueError):
        async with borrow_parked_opening(sess) as alias:
            assert alias is source and source.pending==1
            raise ValueError("cancel publication")
    assert source.pending==0
    source.owners=0
    async with borrow_parked_opening(sess) as alias:
        assert alias is None


def test_reclassifies_only_kv_already_in_the_gross_peak_and_keeps_full_growth():
    for prefix,scratch in itertools.product((4,64),(12,64,128)):
        kw = {"require_next":True,"next_turn":(80+scratch,19,scratch,8)}
        assert protect_opening(SimpleNamespace(reservation_kwargs=kw),None,prefix,physical=True)
        transient,growth,kv,tokens = kw["next_turn"]
        assert growth==19+prefix and transient-kv==80 and tokens==8
        assert transient+growth==80+19+max(scratch,prefix)


def test_private_fallback_is_only_on_physical_entry_refusal():
    shared, private = (12,60,0,2),(24,12,12,2)
    error = GpuReservationRejected(phase="prefill",required_bytes=60,free_bytes=11,safety_margin_bytes=0)
    calls=[]
    @contextmanager
    def reserve(**kw):
        calls.append(kw)
        if kw["next_turn"]==shared:
            raise error
        yield
    kwargs = dict(next_turn=shared,require_next=True,device=0)
    with admit_cold_opening(SimpleNamespace(reservation=reserve),kwargs,private) as shared_path:
        assert shared_path is False
    assert calls==[kwargs,dict(kwargs,next_turn=private)]
    calls.clear()
    @contextmanager
    def accepted(**kw):
        calls.append(kw)
        yield
    with pytest.raises(GpuReservationRejected):
        with admit_cold_opening(SimpleNamespace(reservation=accepted),kwargs,private):
            raise error
    assert calls==[kwargs]
