import hashlib
import weakref
from dataclasses import dataclass

import pytest
import torch

from state_census.collector import EagerStateCollector


def test_aliases_and_sliced_views_share_storage_with_view_metadata():
    base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    sliced = base[1:4:2, 1:4]

    snapshot = EagerStateCollector("alias-run").capture(
        "after-step",
        {"whole": base, "slice": sliced},
    )

    assert len(snapshot.storages) == 1
    assert len(snapshot.views) == 2
    assert {view.storage_id for view in snapshot.views} == {snapshot.storages[0].storage_id}
    by_path = {view.root_path: view for view in snapshot.views}
    slice_view = by_path['roots["slice"]']
    assert slice_view.root_provenance == "explicit"
    assert slice_view.shape == (2, 3)
    assert slice_view.stride == (8, 1)
    assert slice_view.storage_offset == 5
    assert snapshot.storages[0].nbytes == base.untyped_storage().nbytes()
    assert snapshot.storages[0].data_ptr_evidence == "diagnostic_only_not_identity"
    assert snapshot.storages[0].root_provenance == ("explicit", "explicit")


def test_tied_module_parameters_and_buffers_keep_duplicate_provenance():
    class TiedModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            shared_parameter = torch.nn.Parameter(torch.arange(4.0))
            self.left = shared_parameter
            self.right = shared_parameter
            shared_buffer = torch.arange(3.0)
            self.register_buffer("first", shared_buffer)
            self.register_buffer("second", shared_buffer)

    snapshot = EagerStateCollector("module-run").capture("loaded", {"model": TiedModule()})

    assert len(snapshot.storages) == 2
    paths = {view.root_path for view in snapshot.views}
    assert paths == {
        'roots["model"].parameter["left"]',
        'roots["model"].parameter["right"]',
        'roots["model"].buffer["first"]',
        'roots["model"].buffer["second"]',
    }
    provenance = {view.root_path: view.root_provenance for view in snapshot.views}
    assert provenance['roots["model"].parameter["left"]'] == "module_parameter"
    assert provenance['roots["model"].buffer["first"]'] == "module_buffer"
    assert sorted(len(storage.view_ids) for storage in snapshot.storages) == [2, 2]
    assert {storage.root_provenance for storage in snapshot.storages} == {
        ("module_parameter", "module_parameter"),
        ("module_buffer", "module_buffer"),
    }


def test_traversal_is_deterministic_for_roots_mappings_sequences_and_dataclasses():
    @dataclass
    class State:
        later: torch.Tensor
        earlier: torch.Tensor

    one = torch.tensor([1.0])
    two = torch.tensor([2.0])
    roots = {
        "z-root": {"z-key": two, "a-key": [one]},
        "a-root": State(later=two, earlier=one),
    }

    first = EagerStateCollector("first").capture("point", roots)
    second = EagerStateCollector("second").capture("point", roots)

    expected_paths = [
        'roots["a-root"].later',
        'roots["a-root"].earlier',
        'roots["z-root"]["a-key"][0]',
        'roots["z-root"]["z-key"]',
    ]
    assert [view.root_path for view in first.views] == expected_paths
    assert [view.root_path for view in second.views] == expected_paths
    assert {view.root_provenance for view in first.views} == {"supported_traversal"}
    assert [storage.root_paths for storage in first.storages] == [
        ('roots["a-root"].later', 'roots["z-root"]["z-key"]'),
        ('roots["a-root"].earlier', 'roots["z-root"]["a-key"][0]'),
    ]
    assert [storage.root_provenance for storage in first.storages] == [
        ("supported_traversal", "supported_traversal"),
        ("supported_traversal", "supported_traversal"),
    ]


def test_cycles_are_reported_without_losing_reachable_tensors():
    tensor = torch.tensor([1.0])
    cyclic = [tensor]
    cyclic.append(cyclic)

    snapshot = EagerStateCollector("cycle-run").capture("point", {"state": cyclic})

    assert [view.root_path for view in snapshot.views] == ['roots["state"][0]']
    assert [(issue.path, issue.reason) for issue in snapshot.issues] == [
        ('roots["state"][1]', "cycle_reference")
    ]


def test_storage_identity_gets_new_epoch_after_absent_boundary():
    tensor = torch.arange(4)
    collector = EagerStateCollector("epoch-run")

    first = collector.capture("first", {"state": tensor})
    consecutive = collector.capture("consecutive", {"state": tensor})
    collector.capture("absent", {})
    reappeared = collector.capture("reappeared", {"state": tensor})

    assert first.storages[0].implementation_token == reappeared.storages[0].implementation_token
    assert first.storages[0].storage_id == consecutive.storages[0].storage_id
    assert first.storages[0].storage_id != reappeared.storages[0].storage_id
    assert first.storages[0].storage_epoch == 0
    assert consecutive.storages[0].storage_epoch == 0
    assert reappeared.storages[0].storage_epoch == 1
    assert "identity:storage_impl_reuse_entirely_between_boundaries_is_unobservable" in reappeared.limitations


def test_storage_token_collision_with_different_live_wrapper_starts_new_epoch():
    tensor = torch.arange(4)
    collector = EagerStateCollector("collision-run")
    first = collector.capture("first", {"state": tensor})
    token = first.storages[0].implementation_token

    different_live_wrapper = torch.arange(2).untyped_storage()
    prior = collector._active_storages[token]
    collector._active_storages[token] = type(prior)(
        storage_id=prior.storage_id,
        storage_epoch=prior.storage_epoch,
        wrapper_ref=weakref.ref(different_live_wrapper),
    )
    collision = collector.capture("collision", {"state": tensor})

    assert collision.storages[0].implementation_token == token
    assert collision.storages[0].storage_id != first.storages[0].storage_id
    assert collision.storages[0].storage_epoch == first.storages[0].storage_epoch + 1
    assert "storage_token_reused" in {issue.reason for issue in collision.issues}


def test_content_hash_covers_full_storage_reached_only_through_slice():
    base = torch.arange(8, dtype=torch.int32)
    sliced = base[2:4]

    snapshot = EagerStateCollector(
        "hash-run",
        hash_contents=True,
        hash_chunk_bytes=3,
    ).capture("point", {"slice": sliced})

    expected = hashlib.sha256(base.numpy().tobytes(order="C")).hexdigest()
    storage = snapshot.storages[0]
    assert storage.content_digest == expected
    assert storage.content_hash_algorithm == "sha256"
    assert storage.content_hash_evidence == "full_pytorch_storage_bytes"


def test_unsupported_objects_and_native_allocation_blindness_are_explicit():
    class NativeHandle:
        pass

    snapshot = EagerStateCollector("coverage-run").capture("point", {"handle": NativeHandle()})

    assert len(snapshot.storages) == 0
    assert [(issue.path, issue.reason) for issue in snapshot.issues] == [
        ('roots["handle"]', "unsupported_root_type")
    ]
    assert "coverage:native_or_custom_allocations_are_not_detected" in snapshot.limitations
    assert "coverage:python_scalar_and_non_tensor_state_are_not_measured" in snapshot.limitations


def test_duplicate_boundary_ids_and_invalid_inputs_are_rejected():
    collector = EagerStateCollector("validation-run")
    collector.capture("point", {})

    with pytest.raises(ValueError, match="already been captured"):
        collector.capture("point", {})
    with pytest.raises(TypeError, match="mapping"):
        collector.capture("another", [])
    with pytest.raises(ValueError, match="hash_chunk_bytes"):
        EagerStateCollector("bad", hash_chunk_bytes=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_storage_capture_and_hash():
    tensor = torch.arange(64, dtype=torch.int16, device="cuda")
    snapshot = EagerStateCollector("cuda-run", hash_contents=True).capture("point", {"tensor": tensor[8:]})

    storage = snapshot.storages[0]
    expected = hashlib.sha256(tensor.cpu().numpy().tobytes(order="C")).hexdigest()
    assert storage.device.startswith("cuda")
    assert storage.content_digest == expected
