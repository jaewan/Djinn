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


def test_resident_ready_wait_pins_exact_donors_until_cancel_or_completion(rig, monkeypatch):
    from contextlib import asynccontextmanager
    from djinn.server import bounded_dispatch, persistent_state_store as stores
    store = stores.PersistentStateStore(device="cpu", session_manager=rig.manager)
    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: store)
    hold = rig.manager.admit_request("s", 3, "resident-probe", time.monotonic() + 10)
    hold.grant_started()
    rig.session._v1_model_owner = ("m", "default")
    site = dict(session_id="s", state_id="row", expected_version=0)
    request = dict(_v1_hold=hold, fingerprint="m", _kv_read={"version": rig.session.content_version},
                   _activation_directives={"patch": [site]})
    with store.request_scope(hold):
        entry = store.persist(state_id="row", session_id="s", tensor=torch.tensor([2.]))
        store.park_session("s")

    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def guarded(ready):
            assert bounded_dispatch._hint.get()[0] == ("ready_read" if ready else "ordinary")
            assert entry.active_borrows == int(ready)
            if ready:
                assert api.current_source("s", "row", 0) is entry.host_tensor
            entered.set()
            await release.wait()
            yield

        async def attempt(req, ready):
            async with api.resident_read_guard(guarded(ready), req, rig.session):
                pass

        waiting = asyncio.create_task(attempt(request, True))
        await asyncio.wait_for(entered.wait(), 2)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert entry.active_borrows == 0
        release.set()
        await attempt(request, True)
        await attempt(dict(request, fingerprint="foreign"), False)
        await attempt(dict(request, _kv_read={"version": rig.session.content_version + 1}), False)
        site["expected_version"] += 1
        await attempt(request, False)
        assert entry.active_borrows == 0 and entry.host_tensor is not None

    try:
        asyncio.run(exercise())
    finally:
        hold.release()


def test_automatic_ticket_requires_a_live_owner_and_a_supported_read(rig, monkeypatch):
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]
    rig.session._v1_model_owner = ("m", "alice")
    monkeypatch.setattr(api, "get_kv_session_manager", lambda: rig.kv)
    hold = rig.manager.admit_request("s", 3, "probe", time.monotonic() + 30)
    hold.grant_started()
    site = dict(state_id="row", session_id="s", expected_version=0)
    req = dict(_v1_hold=hold, _kv_probe=True, _logits_reduction="last_token", fingerprint="m",
               tenant_id="alice", inputs={"input_ids": torch.tensor([[1]])}, _activation_directives={"patch": [site]})
    try:
        assert api.automatic_ticket(req).as_dict() == ticket
        for change in (dict(tenant_id="bob"), dict(fingerprint="other"), dict(_exactness="bitwise"),
                       dict(_activation_directives={"capture": [site]}),
                       dict(_activation_directives={"patch": [dict(site, value="inline")]}),
                       dict(_activation_directives={"patch": [dict(site, session_id="other")]})):
            assert api.automatic_ticket(dict(req, **change)) is None
    finally:
        hold.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["moved", "refused", "indeterminate"])
async def test_joined_repark_failure_reports_structured_progress_and_only_confirmed_ticket(monkeypatch, outcome):
    from djinn.server import owned_phase
    placement = {"outcome": outcome, "ticket": {"park_id": "second"} if outcome == "moved" else None}
    partial = dict(status="error", code="PHASE_TRANSITION_PARTIAL",
                   progress={"kv_placement": placement, "persistent_state": {"failed_states": 1}})

    async def transition(sid, phase, hold, ticket=None, **kwargs):
        return {"status": "ok"} if phase == "COMPUTE" else partial

    async def forward(req):
        return {"status": "success", "result": torch.ones(1)}

    monkeypatch.setattr(owned_phase, "_transition", transition)
    hold = SimpleNamespace(lease=SimpleNamespace(session_id="s"), check=lambda: None)
    server = SimpleNamespace(_execute_model_steps=forward, _v1_error=DjinnServer._v1_error)
    result = await api._joined(server, {}, hold, None)
    assert result["code"] == "PARKED_PROBE_REPARK_FAILED" and "result" not in result
    receipt = result["metrics"]["parked_probe"]
    assert receipt["repark"] == partial and "answer_ready" in receipt and not receipt["output_in_reply"]
    assert receipt.get("ticket") == placement["ticket"] and "parked_complete" not in receipt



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



@pytest.mark.parametrize("cause", ["close", "fence"])
def test_inflight_close_and_unknown_completion_own_the_host_image(rig, monkeypatch, cause):
    from djinn.server import completion_safe_launch as completion
    from djinn.server import persistent_state_store as stores
    from djinn.server.session_manager import SessionLeaseInvalid
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]
    rig.session._v1_model_owner = ("m", "default")
    server = rig.server
    server._v1_error = DjinnServer._v1_error
    monkeypatch.setenv("DJINN_PARKED_PROBE","1")
    monkeypatch.setattr(api,"get_kv_session_manager",lambda:rig.kv)
    store=stores.PersistentStateStore(device="cpu",session_manager=rig.manager)
    monkeypatch.setattr(stores,"get_persistent_state_store",lambda:store)
    hold=rig.manager.admit_request("s",3,"read",time.monotonic()+60,probe=True)
    hold.grant_started()
    req=dict(_v1_hold=hold,fingerprint="m",_kv_probe=True,_logits_reduction="last_token",
             inputs={"input_ids":torch.tensor([[1]])})
    async def run():
        entered,resume=asyncio.Event(),asyncio.Event()
        async def forward(*_,parked):
            entered.set()
            await resume.wait()
            if cause=="fence":
                completion.mark_gpu_completion_unknown(RuntimeError("injected fence"),owners=(parked,))
            return {"status":"success"}
        server._execute_model_steps=forward
        task=asyncio.create_task(api.execute_parked_probe(server,req,dict(mode="parked_read",ticket=ticket)))
        await asyncio.wait_for(entered.wait(),1)
        mapping=rig.pool.swapped_sessions["s"]
        assert mapping.restore_token is not None
        if cause=="close":
            rig.manager.begin_close(hold.lease,expected_epoch=hold.epoch)
            resume.set()
            with pytest.raises(SessionLeaseInvalid):
                await task
            assert mapping.restore_token is None
        else:
            resume.set()
            with pytest.raises(completion.GpuCompletionUnknown):
                await task
            assert mapping.restore_token is not None
            with pytest.raises(RuntimeError,match="pending"):
                rig.pool.release_session("s")
            assert completion.quarantine_if_completion_unknown(hold)
            # Simulated worker teardown only: release quarantined test doubles.
            monkeypatch.setattr(completion,"_completion_fault",None)
            for owner in completion._quarantine:
                if hasattr(owner,"close"):
                    owner.close()
        hold.release()
    asyncio.run(run())



@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_joined", [False, True])
async def test_joined_turn_excludes_later_peer_dispatches_and_releases_on_cancel(cancel_joined):
    from djinn.server.bounded_dispatch import ModelDispatch
    gate = ModelDispatch()
    entered, let_finish = asyncio.Event(), asyncio.Event()
    order = []

    async def joined():
        async with gate.turn(joined=True):
            order.append("restore")
            entered.set()
            await let_finish.wait()
            order.extend(["probe", "repark"])

    async def peer():
        async with gate.turn():
            order.append("peer")

    async with gate.turn():
        async with gate.turn():
            assert gate.active == 2
        task = asyncio.create_task(joined())
        await asyncio.sleep(0)
        later = asyncio.create_task(peer())
        await asyncio.sleep(0)
        assert not order
    await asyncio.wait_for(entered.wait(), 1)
    assert order == ["restore"] and not later.done()
    if cancel_joined:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        let_finish.set()
        await task
    await asyncio.wait_for(later, 1)
    assert order == (["restore","peer"] if cancel_joined else ["restore","probe","repark","peer"])


@pytest.mark.asyncio
@pytest.mark.parametrize("withdraw", [False, True])
async def test_joined_partial_restore_returns_donor_and_preserves_capacity_error(monkeypatch, withdraw):
    from djinn.server import owned_phase
    entered, release = asyncio.Event(), asyncio.Event()
    phases = []

    async def transition(sid, phase, hold, ticket=None, **kwargs):
        phases.append(phase)
        if phase == "COMPUTE":
            entered.set()
            await release.wait()
            return dict(status="error", code="RESOURCE_EXHAUSTED",
                        progress={"persistent_state":{"moved_bytes":8192}})
        return dict(status="ok", kv_placement={"outcome":"already_parked","ticket":{"park_id":"original"}})

    monkeypatch.setattr(owned_phase, "_transition", transition)
    hold = SimpleNamespace(lease=SimpleNamespace(session_id="alice"))
    task = asyncio.create_task(api._joined(SimpleNamespace(), {}, hold, None))
    await entered.wait()
    if withdraw:
        task.cancel()
    release.set()
    if withdraw:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await task
        assert result["code"] == "RESOURCE_EXHAUSTED"
        receipt = result["metrics"]["parked_probe"]
        assert receipt["job_acquired"] <= receipt["parked_complete"] <= receipt["job_complete"]
        assert receipt["ticket"] == {"park_id":"original"} and "answer_ready" not in receipt
    assert phases == ["COMPUTE", "IO_WAIT"]


@pytest.mark.asyncio
async def test_cancel_joined_waiting_for_earlier_work_reopens_admission():
    from djinn.server.bounded_dispatch import ModelDispatch
    gate = ModelDispatch()
    async def enter(joined):
        async with gate.turn(joined=joined):
            return True
    async with gate.turn():
        waiting = asyncio.create_task(enter(True))
        await asyncio.sleep(0)
        later = asyncio.create_task(enter(False))
        await asyncio.sleep(0)
        assert not later.done()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert await asyncio.wait_for(later, 1)
