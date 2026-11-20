"""R9-AK real CPU storage/copy controls; these establish no CUDA/DMA result."""
import copy
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.server.model_cache_v23 import ModelCacheV23
from djinn.server import ring_buffer_model_cache as attachment
from OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement import images as im


class Model(torch.nn.Module):
    def __init__(self, identity="a", *, tied=False):
        super().__init__()
        self.config = SimpleNamespace(_name_or_path="fixture-" + identity,
                                      _commit_hash=identity * 40)
        self.layer = torch.nn.Linear(4, 4).half()
        if tied:
            self.alias = torch.nn.Linear(4, 4, bias=False).half()
            self.alias.weight = self.layer.weight
        self.register_buffer("auxiliary", torch.ones(4, dtype=torch.float16), persistent=False)
        self.eval()

    def forward(self, value):
        return self.layer(value) + self.auxiliary


def attach(cache, ring, streamer, fingerprint, model):
    from djinn.server.model_cache_v23 import digest_state_dict
    state = model.state_dict()
    cache._digests[fingerprint] = digest_state_dict(state, 'full')
    registration = ring.register_model(fingerprint, state, content_digest=cache._digests[fingerprint])
    manager = RingBufferHookManager(model, ring, fingerprint, streamer=streamer,
                                   layer_names=registration.layer_names)
    manager.install_hooks()
    model._djinn_ring_streaming = manager
    with cache.lock:
        cache._publish_model_locked(fingerprint, model)
    return manager


def transition(cache, fingerprint, action):
    with cache.ring_turnover_scope(fingerprint, assert_quiescent=lambda: None) as permit:
        return getattr(cache, action + "_ring_model")(fingerprint, permit=permit)


def fixture(monkeypatch, *, mode="reuse_image", tied=False, model_count=2):
    torch.manual_seed(92)
    ring = WeightRingBuffer(512 if tied else 256, "cpu")
    streamer = WeightStreamer(ring, torch.device("cpu"))
    monkeypatch.setitem(attachment._SHARED_RING, 0, (ring, streamer))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device("cpu")))
    models, expected, prepared = {}, {}, []
    for fingerprint in ("a", "b")[:model_count]:
        model = models[fingerprint] = Model(fingerprint, tied=tied)
        expected[fingerprint] = copy.deepcopy(model)
        attach(cache, ring, streamer, fingerprint, model)
        result = transition(cache, fingerprint, "retire")
        assert "retirement_image" not in result
        prepared.append(im.capture_retired_image(cache, fingerprint,
                         revision=fingerprint * 40, require_pinned=False))
    provider = im.install_provider(cache, prepared, mode=mode)
    provider.assert_integrity()
    return cache, ring, streamer, models, expected, provider


@pytest.mark.parametrize("mode", ["copy_back", "reuse_image"])
def test_actual_a_b_a_overwrite_same_image_owners_outputs_and_parameter_identity(monkeypatch, mode):
    cache, ring, _, models, expected, provider = fixture(monkeypatch, mode=mode)
    before = provider.inventory()
    parameter_ids = {fp: [id(t) for t in model.parameters()] for fp, model in models.items()}
    value = torch.arange(8, dtype=torch.float16).view(2, 4)
    ring_after_a = None
    for fingerprint in ("a", "b", "a"):
        transition(cache, fingerprint, "reactivate")
        if fingerprint == "a" and ring_after_a is None:
            ring_after_a = ring.buffer.clone()
        elif fingerprint == "b":
            assert not torch.equal(ring.buffer, ring_after_a)
        with torch.no_grad():
            assert torch.equal(models[fingerprint](value), expected[fingerprint](value))
        active_inventory = provider.inventory()
        assert active_inventory["unique_storage_bytes"] == before["unique_storage_bytes"]
        row = next(x for x in active_inventory["images"] if x["fingerprint"] == fingerprint)
        assert row["active"] and all(x["device"] == "cpu" for x in row["tensors"])
        receipt = transition(cache, fingerprint, "retire")["retirement_image"]
        assert receipt["candidate_resident_weight_bytes"] == 40
        assert receipt["copied_resident_weight_bytes"] == (40 if mode == "copy_back" else 0)
        assert receipt["resident_copy_calls"] == (2 if mode == "copy_back" else 0)
        assert [id(t) for t in models[fingerprint].parameters()] == parameter_ids[fingerprint]
    assert provider.assert_integrity()["phase"] == "verification"
    released = provider.release()
    assert released["weakref_views_alive_after"] == 0
    assert released["remaining_image_storage_bytes"] == 0
    assert provider.inventory()["unique_storage_bytes"] == 0


@pytest.mark.parametrize("mode", ["copy_back", "reuse_image"])
def test_real_copy_calls_distinguish_modes_no_new_destination_and_preserve_aux(monkeypatch, mode):
    cache, _, _, models, _, provider = fixture(monkeypatch, mode=mode, model_count=1)
    transition(cache, "a", "reactivate")
    with torch.no_grad():
        models["a"].auxiliary.add_(13)
    host_ids = {row["storage_id"] for row in provider.inventory()["images"][0]["tensors"]}
    calls = []
    original_copy, original_empty = torch.Tensor.copy_, torch.empty
    def observed_copy(destination, source, *args, **kwargs):
        if destination.untyped_storage()._cdata in host_ids:
            calls.append(destination.numel() * destination.element_size())
        return original_copy(destination, source, *args, **kwargs)
    def forbid_destination(*args, **kwargs):
        pytest.fail("measured retirement allocated a new resident host destination")
    monkeypatch.setattr(torch.Tensor, "copy_", observed_copy)
    monkeypatch.setattr(torch, "empty", forbid_destination)
    result = transition(cache, "a", "retire")
    assert calls == ([32, 8] if mode == "copy_back" else [])
    assert torch.equal(models["a"].auxiliary, torch.full((4,), 14, dtype=torch.float16))
    monkeypatch.setattr(torch, "empty", original_empty)
    transition(cache, "a", "reactivate")
    assert torch.equal(models["a"].auxiliary, torch.full((4,), 14, dtype=torch.float16))
    assert result["resident_d2h_bytes"] == result["auxiliary_d2h_bytes"] == 0


@pytest.mark.parametrize("mode", ["copy_back", "reuse_image"])
def test_tied_parameter_alias_preserved_and_unique_bytes_not_double_counted(monkeypatch, mode):
    cache, _, _, models, _, provider = fixture(monkeypatch, mode=mode, tied=True, model_count=1)
    inventory = provider.inventory()
    assert inventory["logical_parameter_bytes"] == 72
    assert inventory["unique_storage_bytes"] == 40
    transition(cache, "a", "reactivate")
    result = transition(cache, "a", "retire")["retirement_image"]
    assert result["candidate_resident_weight_bytes"] == 40
    assert models["a"].layer.weight is models["a"].alias.weight
    assert provider.assert_integrity()["verified"]


@pytest.mark.parametrize("mutation", ["image_missing", "view_is_parameter", "view_is_ring", "revision",
    "generation", "shape", "parameter_replaced", "mode", "allocation", "requires_pinned"])
def test_preflight_defects_refuse_before_any_copy_or_detachment(monkeypatch, mutation):
    cache, ring, _, models, _, provider = fixture(monkeypatch, mode="copy_back", model_count=1)
    transition(cache, "a", "reactivate")
    model, image = models["a"], provider._images["a"]
    manager = model._djinn_ring_streaming
    if mutation == "image_missing":
        provider._images.pop("a")
    elif mutation == "view_is_parameter":
        image._views[0] = model.layer.weight
    elif mutation == "view_is_ring":
        image._views[0] = model.layer.weight.detach()
    elif mutation == "revision":
        model.config._commit_hash = "c" * 40
    elif mutation == "generation":
        image.generation += 1
    elif mutation == "shape":
        image._views[0] = image._views[0].view(2, 8)
    elif mutation == "parameter_replaced":
        model.layer.weight = torch.nn.Parameter(model.layer.weight.detach())
    elif mutation == "mode":
        provider._mode = "reuse_image"
    elif mutation == "allocation":
        ring.registrations["a"].layer_allocations["layer.bias"].offset = 10**6
    else:
        image.require_pinned = True
    def forbidden(*args, **kwargs):
        pytest.fail("preflight defect wrote authoritative storage")
    monkeypatch.setattr(torch.Tensor, "copy_", forbidden)
    with pytest.raises(RuntimeError, match="R9AK_IMAGE_REFUSED"):
        transition(cache, "a", "retire")
    assert ring.registrations.get("a") is not None
    assert model._djinn_ring_streaming is manager
    assert not getattr(model, "_djinn_ring_retired", False)
    assert not getattr(model, "_djinn_ring_turnover_failed", False)


@pytest.mark.parametrize("phase", ["copy", "aux", "remove_hooks"])
def test_failure_after_retained_write_poisons_before_marker_and_keeps_backing(monkeypatch, phase):
    cache, ring, _, models, _, provider = fixture(monkeypatch, mode="copy_back", model_count=1)
    transition(cache, "a", "reactivate")
    image, model = provider._images["a"], models["a"]
    manager = model._djinn_ring_streaming
    refs = [weakref.ref(value) for value in image._views.values()]
    original_copy, original_to = torch.Tensor.copy_, torch.Tensor.to
    calls = []
    def fail_copy(destination, source, *args, **kwargs):
        calls.append(1)
        original_copy(destination, source, *args, **kwargs)
        raise RuntimeError("injected after partial authority write")
    if phase == "copy":
        monkeypatch.setattr(torch.Tensor, "copy_", fail_copy)
    elif phase == "aux":
        def fail_aux(tensor, *args, **kwargs):
            if tensor.untyped_storage()._cdata == model.auxiliary.untyped_storage()._cdata:
                raise RuntimeError("injected auxiliary preservation failure")
            return original_to(tensor, *args, **kwargs)
        monkeypatch.setattr(torch.Tensor, "to", fail_aux)
    else:
        def fail_remove():
            raise RuntimeError("injected hook removal failure")
        monkeypatch.setattr(manager, "remove_hooks", fail_remove)
    with pytest.raises(RuntimeError, match="injected"):
        transition(cache, "a", "retire")
    assert provider.poisoned and not image.valid
    assert model._djinn_ring_turnover_failed and "a" in ring.registrations
    assert all(ref() is not None for ref in refs)
    if phase != "remove_hooks":
        assert not model._djinn_ring_retired  # failure preceded old marker
    with pytest.raises(RuntimeError, match="RING_MODEL_RETIRED"):
        model.layer(torch.ones(1, 4, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="RING_MODEL_RETIRED"):
        model(torch.ones(1, 4, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="RING_RETIREMENT_FAILED"):
        transition(cache, "a", "retire")
    with pytest.raises(RuntimeError, match="R9AK_IMAGE_REFUSED"):
        provider.release()


@pytest.mark.parametrize("mode", ["copy_back", "reuse_image"])
def test_fence_and_disjoint_neighbor_precede_real_detachment(monkeypatch, mode):
    cache, ring, _, models, _, provider = fixture(monkeypatch, mode=mode)
    transition(cache, "a", "reactivate")
    transition(cache, "b", "reactivate")
    registration = ring.registrations["b"]
    neighbor = ring.buffer[registration.buffer_start_offset:registration.buffer_end_offset].clone()
    manager = models["a"]._djinn_ring_streaming
    original, calls = manager._retire_quiescent_to_host, []
    def detached(**kwargs):
        assert calls == ["fence"]
        calls.append("detach")
        return original(**kwargs)
    monkeypatch.setattr(manager, "_retire_quiescent_to_host", detached)
    monkeypatch.setattr(ring, "device", torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("fence"))
    transition(cache, "a", "retire")
    assert calls == ["fence", "detach"]
    assert torch.equal(ring.buffer[registration.buffer_start_offset:registration.buffer_end_offset], neighbor)


def test_integrity_detects_host_corruption_and_mutable_weight_counterexample(monkeypatch):
    cache, _, _, models, _, provider = fixture(monkeypatch, model_count=1)
    transition(cache, "a", "reactivate")
    original = models["a"].layer.weight.detach().clone()
    with torch.no_grad():
        models["a"].layer.weight.add_(1)  # deliberately unsupported weight mutation
    transition(cache, "a", "retire")
    assert torch.equal(models["a"].layer.weight, original)
    # Reuse correctly restores the immutable image, NOT unsupported weight edits.
    provider._images["a"]._views[0].add_(2)
    with pytest.raises(RuntimeError, match="immutable parameter bytes changed"):
        provider.assert_integrity()
    assert provider.poisoned


def test_provider_owns_views_across_manager_gc_and_requires_terminal_integrity(monkeypatch):
    cache, _, _, models, _, provider = fixture(monkeypatch, model_count=1)
    transition(cache, "a", "reactivate")
    manager_ref = weakref.ref(models["a"]._djinn_ring_streaming)
    transition(cache, "a", "retire")
    gc.collect()
    assert manager_ref() is None
    assert cache._ring_retirement_source_provider is provider
    assert all(ref() is not None for ref in provider._images["a"]._view_refs)
    with pytest.raises(RuntimeError, match="terminal integrity"):
        provider.release()
    provider.assert_integrity()
    assert provider.release()["weakref_views_alive_after"] == 0
    with pytest.raises(RuntimeError, match="R9AK_IMAGE_REFUSED"):
        transition(cache, "a", "reactivate")


def test_mode_read_only_single_install_and_capture_require_real_pinning(monkeypatch):
    cache, _, _, models, _, provider = fixture(monkeypatch, model_count=1)
    with pytest.raises(AttributeError):
        provider.mode = "copy_back"
    with pytest.raises(RuntimeError, match="one complete"):
        im.install_provider(cache, list(provider._images.values()), mode="copy_back")
    with pytest.raises(RuntimeError, match="mode must"):
        im.install_provider(cache, list(provider._images.values()), mode="1")
    with pytest.raises(RuntimeError, match="pinned CPU"):
        im.RetiredImage(cache, "a", models["a"], revision="a" * 40,
                        generation=1, require_pinned=True)


def test_reactivation_failure_poison_retains_image_and_old_guards(monkeypatch):
    cache, ring, _, models, _, provider = fixture(monkeypatch, model_count=1)
    def fail(**kwargs):
        raise RuntimeError("injected attach failure")
    monkeypatch.setattr(attachment, "attach_ring_streaming", fail)
    with pytest.raises(RuntimeError, match="injected attach"):
        transition(cache, "a", "reactivate")
    assert provider.poisoned and models["a"]._djinn_ring_turnover_failed
    assert provider._images["a"]._views and not ring.registrations
    with pytest.raises(RuntimeError, match="RING_MODEL_RETIRED"):
        models["a"].layer(torch.ones(1, 4, dtype=torch.float16))


def test_terminal_integrity_must_follow_last_transition_not_merely_run_twice(monkeypatch):
    cache, _, _, _, _, provider = fixture(monkeypatch, model_count=1)
    provider.assert_integrity()  # two early checks do not qualify later release
    transition(cache, "a", "reactivate")
    transition(cache, "a", "retire")
    with pytest.raises(RuntimeError, match="terminal integrity"):
        provider.release()
    provider.assert_integrity()
    assert provider.release()["released"]


@pytest.mark.parametrize("mode", ["copy_back", "reuse_image"])
def test_reclamation_failure_keeps_registration_and_poisoned_census(monkeypatch, mode):
    cache, ring, _, models, _, provider = fixture(monkeypatch, mode=mode)
    transition(cache, "a", "reactivate")
    def fail_reclaim(*args, **kwargs):
        raise RuntimeError("injected reclaim refusal")
    monkeypatch.setattr(ring, "_forget_retired_registration", fail_reclaim)
    with pytest.raises(RuntimeError, match="injected reclaim"):
        transition(cache, "a", "retire")
    assert "a" in ring.registrations
    census = provider.inventory()
    assert census["poisoned"] and not census["observation_validated"]
    assert census["unique_storage_bytes"] == 80
    assert all(not image["valid"] for image in census["images"])
    assert all(model._djinn_ring_turnover_failed for model in models.values())


def test_reattachment_abort_not_only_exception_poisons_retained_authority(monkeypatch):
    cache, _, _, models, _, provider = fixture(monkeypatch, model_count=1)
    def aborted(**kwargs):
        raise KeyboardInterrupt("injected synchronous abort")
    monkeypatch.setattr(attachment, "attach_ring_streaming", aborted)
    with pytest.raises(KeyboardInterrupt, match="synchronous abort"):
        transition(cache, "a", "reactivate")
    assert provider.poisoned and models["a"]._djinn_ring_turnover_failed


def test_reuse_guard_failure_after_first_install_poisons_before_old_marker(monkeypatch):
    cache, ring, _, models, _, provider = fixture(monkeypatch, mode="reuse_image")
    transition(cache, "a", "reactivate")
    model = models["a"]
    manager = model._djinn_ring_streaming
    image_refs = [weakref.ref(view) for view in provider._images["a"]._views.values()]
    original = model.layer.register_forward_pre_hook
    attempts = []
    def fail_once(hook, *args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            # The root's guard was installed by the same list comprehension;
            # its incomplete result has not installed the old retired marker.
            assert model._forward_pre_hooks
            assert not model._djinn_ring_retired
            raise RuntimeError("injected after first guard installation")
        return original(hook, *args, **kwargs)
    monkeypatch.setattr(model.layer, "register_forward_pre_hook", fail_once)
    with pytest.raises(RuntimeError, match="after first guard installation"):
        transition(cache, "a", "retire")
    assert not model._djinn_ring_retired
    assert model._djinn_ring_streaming is manager and "a" in ring.registrations
    assert provider.poisoned and all(model._djinn_ring_turnover_failed for model in models.values())
    assert all(ref() is not None for ref in image_refs)
    assert not any(event.get("schema") == "r9ak-retirement-selection/1"
                   for event in provider.events)
    with pytest.raises(RuntimeError, match="RING_MODEL_RETIRED"):
        model(torch.ones(1, 4, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="RING_MODEL_RETIRED"):
        model.layer(torch.ones(1, 4, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="RING_RETIREMENT_FAILED"):
        transition(cache, "a", "retire")


def test_no_cuda_initialization_from_cpu_fixture():
    assert not torch.cuda.is_initialized()
