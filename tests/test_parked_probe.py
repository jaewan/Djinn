"""Parked-read arithmetic, immutable images and cancellation at the ticket boundary."""
import asyncio
from contextlib import nullcontext
import time
from types import SimpleNamespace

import pytest
import torch
from djinn.server import parked_probe as api
from djinn.server.server import DjinnServer
from djinn.server.probe_kv import HostProbeKV, prepare_probe_kv
from tests.test_owned_phase_ticket_e2e import rig, store_mode, phase
from tests.test_probe_kv import make_model


@pytest.mark.parametrize("tokens", [1, 5])
def test_host_image_reads_match_full_logits_and_remain_reusable(tokens):
    model = make_model("sdpa")
    ids = torch.arange(8)[None]
    with torch.inference_mode():
        pairs = tuple(model.model(input_ids=ids, use_cache=True).past_key_values)
        saved = tuple(tuple(t.clone() for t in pair) for pair in pairs)
        suffix = torch.arange(tokens)[None]
        expected = model(input_ids=suffix, past_key_values=pairs).logits
        for _ in range(2):
            temp = prepare_probe_kv(model, pairs, tokens, device="cpu", host_backed=True)
            assert isinstance(temp, HostProbeKV)
            assert torch.equal(model(input_ids=suffix, past_key_values=temp).logits, expected)
            assert temp.next_layer == len(pairs)
            assert all(torch.equal(a,b) for x,y in zip(pairs,saved) for a,b in zip(x,y))


def test_ticket_read_replay_cancel_close_version_and_epoch(rig, monkeypatch):
    from djinn.server import persistent_state_store as stores
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]
    server = rig.server
    server._v1_error = DjinnServer._v1_error
    rig.session._v1_model_owner = ("m", "default")
    monkeypatch.setenv("DJINN_PARKED_PROBE", "1")
    monkeypatch.setattr(api, "get_kv_session_manager", lambda: rig.kv)
    store = stores.PersistentStateStore(device="cpu", session_manager=rig.manager)
    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: store)
    hold = rig.manager.admit_request("s", 3, "read", time.monotonic()+60)
    hold.grant_started()
    with store.request_scope(hold):
        store.persist(state_id="row", session_id="s", tensor=torch.tensor([2.]))
        store.park_session("s")
    site = dict(session_id="s", state_id="row", expected_version=0)
    req = dict(_v1_hold=hold, fingerprint="m", _kv_probe=True, _logits_reduction="last_token",
               inputs={"input_ids": torch.tensor([[1]])}, _activation_directives={"patch":[site]})
    spec = dict(mode="parked_read",ticket=ticket)
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        async def forward(request, parked):
            assert parked.session.is_swapped and parked.session.kv_cache is None
            assert rig.pool.swapped_sessions["s"].restore_token is not None
            assert api.current_source("s","row",0).item() == 2
            entered.set()
            await release.wait()
            return {"status":"success"}
        server._execute_model_steps = forward
        try:
            task = asyncio.create_task(api.execute_parked_probe(server, req, spec))
            await asyncio.wait_for(entered.wait(), 2)
            blocked = asyncio.create_task(rig.kv.check_park_ticket("s", rig.session.park_ticket))
            await asyncio.sleep(0)
            assert not blocked.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await blocked is None
            assert rig.pool.swapped_sessions["s"].restore_token is None
            release.set()
            for _ in range(2):
                result = await api.execute_parked_probe(server, req, spec)
                assert result["status"] == "success", result
                assert result["metrics"]["parked_probe"]["ticket"] == ticket
            for key,value,code in (("lease_epoch",4,"STALE_PARK_TICKET"),("session_id","t","STALE_PARK_TICKET"),
                                   ("park_id","superseded","STALE_PARK_TICKET")):
                result = await api.execute_parked_probe(server, req, dict(spec,ticket=dict(ticket,**{key:value})))
                assert result["code"] == code
            for directive,code in ((dict(site,expected_version=1),"STATE_VERSION_CONFLICT"),
                                    (dict(site,session_id="t"),"STATE_OWNERSHIP_VIOLATION")):
                bad = dict(req,_activation_directives={"patch":[directive]})
                assert (await api.execute_parked_probe(server,bad,spec))["code"] == code
            assert (await api.execute_parked_probe(server,dict(req,_activation_directives={"capture":[site]}),spec))["code"] == "PARKED_PROBE_INVALID"
            assert store._require("row","s").active_borrows == 0
            assert rig.session.park_ticket.as_dict() == ticket
        finally:
            hold.release()
    asyncio.run(exercise())



@pytest.mark.asyncio
async def test_one_overtake_protects_age_cancelled_winner_and_mutation():
    from djinn.server.bounded_dispatch import BoundedDispatchLock, dispatch_hint
    lock = BoundedDispatchLock()
    order = []
    await lock.acquire()
    async def waiter(name, kind):
        with dispatch_hint(kind, time.monotonic() + 5):
            await lock.acquire()
        try:
            order.append(name)
        finally:
            lock.release()
    tasks = []
    for name, kind in (("mutate","ordinary"),("bob","long_read"),("alice","short"),("carol","short")):
        tasks.append(asyncio.create_task(waiter(name,kind)))
        await asyncio.sleep(0)
    lock.release()
    await asyncio.gather(*tasks)
    assert order == ["mutate","alice","bob","carol"] and lock.overtakes == 1
    await lock.acquire()
    lost = asyncio.create_task(waiter("lost","ordinary"))
    await asyncio.sleep(0)
    live = asyncio.create_task(waiter("live","ordinary"))
    await asyncio.sleep(0)
    lock.release()
    lost.cancel()
    await asyncio.gather(lost, return_exceptions=True)
    await asyncio.wait_for(live, 1)
    assert order[-1] == "live" and not lock.locked()

