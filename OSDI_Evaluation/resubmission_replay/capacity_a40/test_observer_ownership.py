"""The real evaluation observer must relinquish registration ownership per poll."""
import ast
import gc
import json
from types import SimpleNamespace
import weakref

import pytest
import torch

from OSDI_Evaluation.capacity_rebase import djinn_public_arm as arm
from OSDI_Evaluation.resubmission_replay.capacity_a40.public_qualification import adapted_sources
from OSDI_Evaluation.resubmission_replay.capacity_a40.service_profile import adapted_profile_sources
from djinn.backend.runtime import host_memory
from djinn.backend.runtime.ring_buffer import WeightRingBuffer


class Pause:
    def __await__(self):
        yield 'observer-paused'


@pytest.mark.parametrize('mode', ['original', 'normal', 'physical', 'profile'])
@pytest.mark.parametrize('restore_old_lifetime', [False, True])
def test_actual_observer_releases_packed_backing_between_polls(mode, restore_old_lifetime,
                                                             monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = host_memory.HostMemoryBudget()
    monkeypatch.setattr(host_memory, '_budget', budget)
    if mode == 'original':
        server = arm.SERVER_CODE
    else:
        client, server = adapted_sources(arm, tmp_path if mode == 'physical' else None)
        if mode == 'profile':
            client, server = adapted_profile_sources(client, server, tmp_path)
        compile(client, '<actual-client>', 'exec')
    compile(server, '<actual-server>', 'exec')
    tree = ast.parse(server)
    function = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                    and node.name == 'observe_registered_models')
    if restore_old_lifetime:
        # Meaningful negative control: restore the former coroutine-local scope
        # while preserving the exact observation statements for this mode.
        helper = next(node for node in function.body if isinstance(node, ast.FunctionDef)
                      and node.name == '_observe_once')
        loop = next(node for node in function.body if isinstance(node, ast.While))
        loop.body = [loop.body[0], *helper.body]
        function.body.remove(helper)
    rows = []
    namespace = dict(asyncio=SimpleNamespace(sleep=lambda _: Pause()), json=json,
                     print=lambda value, **kwargs: rows.append(json.loads(value.split('=', 1)[1])))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 '<actual-observer-function>', 'exec'), namespace)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False) for _ in range(4)])
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact', host_backing='pinned')
    registration = ring.register_model('fp', model.state_dict())
    model._djinn_ring_streaming = SimpleNamespace(model=model, model_id='fp', ring_buffer=ring,
                                                 streamer=SimpleNamespace(_staging_pool=[]))
    cache = SimpleNamespace(models={'fp': model})
    cache.get_model = cache.models.get
    monkeypatch.setattr('djinn.server.model_cache_v23.get_model_cache_v23', lambda: cache)
    old_registration = weakref.ref(registration)
    old_storages = {block.host_buffer.untyped_storage()._cdata
                    for block in registration.blocks if not block.is_resident}
    del registration
    observer = namespace['observe_registered_models']()
    try:
        assert observer.send(None) == 'observer-paused'
        assert observer.send(None) == 'observer-paused'
        assert len(rows) == 1 and rows[0]['fingerprint'] == 'fp'
        assert rows[0]['ring_alloc_dtypes'] == ['torch.float32']
        ring.registrations.clear()  # Sole runtime owner relinquishes backing.
        gc.collect()
        assert observer.send(None) == 'observer-paused'  # Seen fingerprint skips assignment.
        gc.collect()
        assert len(rows) == 1
        if restore_old_lifetime:
            assert old_registration() is not None
            assert old_storages <= set(budget._storages)
        else:
            assert old_registration() is None
            assert old_storages.isdisjoint(budget._storages)
    finally:
        observer.close()
    gc.collect()
    assert old_registration() is None
    assert old_storages.isdisjoint(budget._storages)
