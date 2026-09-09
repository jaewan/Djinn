"""Phase-0 falsification probe: does the current Djinn persistent-state contract
preserve (a) stride/layout, (b) alias/view topology, (c) RNG state?

CPU-only, no server, no GPU. Read-only with respect to the repository.
"""
import json
import sys

import torch

from djinn.server.persistent_state_store import PersistentStateStore

OUT = {}


def probe_stride():
    """Guarantee #4 requires exact dtype, shape, stride, storage offset."""
    store = PersistentStateStore(device=torch.device("cpu"))
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    view = base.t()  # non-contiguous, stride (1, 6)
    store.persist(state_id="s_stride", session_id="sess", tensor=view)
    got = store.read(state_id="s_stride", session_id="sess")
    return {
        "in_shape": list(view.shape),
        "in_stride": list(view.stride()),
        "in_contiguous": view.is_contiguous(),
        "out_shape": list(got.shape),
        "out_stride": list(got.stride()),
        "out_contiguous": got.is_contiguous(),
        "values_equal": bool(torch.equal(view, got)),
        "stride_preserved": list(view.stride()) == list(got.stride()),
    }


def probe_storage_offset():
    store = PersistentStateStore(device=torch.device("cpu"))
    base = torch.arange(20, dtype=torch.float32)
    view = base[5:15]  # storage_offset 5
    store.persist(state_id="s_off", session_id="sess", tensor=view)
    got = store.read(state_id="s_off", session_id="sess")
    return {
        "in_storage_offset": view.storage_offset(),
        "out_storage_offset": got.storage_offset(),
        "values_equal": bool(torch.equal(view, got)),
        "offset_preserved": view.storage_offset() == got.storage_offset(),
    }


def probe_alias_topology():
    """Two states carved from ONE storage. Natively they alias: writing through
    one is visible through the other. Does Djinn preserve that relationship?"""
    store = PersistentStateStore(device=torch.device("cpu"))
    base = torch.zeros(8, dtype=torch.float32)
    left = base[:4]
    right = base[4:]
    # native aliasing check on the source objects
    base[0] = 99.0
    native_alias = bool(left[0].item() == 99.0)
    base[0] = 0.0

    store.persist(state_id="s_left", session_id="sess", tensor=left)
    store.persist(state_id="s_right", session_id="sess", tensor=right)

    # Mutate one state through the supported API.
    store.write(
        state_id="s_left",
        session_id="sess",
        tensor=torch.full((4,), 7.0, dtype=torch.float32),
    )
    got_left = store.read(state_id="s_left", session_id="sess")
    got_right = store.read(state_id="s_right", session_id="sess")

    # Do the two restored states share a storage, as the originals did?
    shared_storage_natively = left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
    shared_storage_after = (
        got_left.untyped_storage().data_ptr() == got_right.untyped_storage().data_ptr()
    )
    return {
        "native_views_alias_one_storage": shared_storage_natively,
        "native_write_visible_through_view": native_alias,
        "restored_states_share_storage": shared_storage_after,
        "alias_topology_preserved": shared_storage_after == shared_storage_natively,
    }


def probe_park_restore_stride():
    store = PersistentStateStore(device=torch.device("cpu"))
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    view = base.t()
    store.persist(state_id="s_pr", session_id="sess", tensor=view)
    park = store.park_session("sess")
    restore = store.restore_session("sess")
    got = store.read(state_id="s_pr", session_id="sess")
    return {
        "parked": park,
        "restored": restore,
        "values_equal_after_round_trip": bool(torch.equal(view, got)),
        "stride_preserved_after_round_trip": list(view.stride()) == list(got.stride()),
    }


def probe_rng_surface():
    """Is there any way to place RNG state under the contract?"""
    import djinn

    public = [n for n in dir(djinn) if not n.startswith("_")]
    rng_named = [n for n in public if "rng" in n.lower() or "seed" in n.lower()
                 or "generator" in n.lower()]
    return {
        "public_symbols": len(public),
        "rng_related_public_symbols": rng_named,
        "rng_surface_exists": bool(rng_named),
    }


if __name__ == "__main__":
    OUT["torch_version"] = torch.__version__
    for name, fn in [
        ("stride", probe_stride),
        ("storage_offset", probe_storage_offset),
        ("alias_topology", probe_alias_topology),
        ("park_restore_stride", probe_park_restore_stride),
        ("rng_surface", probe_rng_surface),
    ]:
        try:
            OUT[name] = fn()
        except Exception as exc:  # record failures, do not hide them
            OUT[name] = {"error": f"{type(exc).__name__}: {exc}"}
    json.dump(OUT, sys.stdout, indent=2, default=str)
    print()
