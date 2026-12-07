"""Restore the parked persistent states a step's patches name, before launch.

Without this, a patch that names a parked state restores it inside the forward
(PersistentStateStore._begin_borrow_locked). That copy is admitted at its allocation
site, but a refusal there comes after GPU work started, so it is final: no pressure
parking, no retry, and the partial forward is wasted. Here the same bytes are admitted
as persistent growth under the step's GPU execution guard before the step's own
admission, so a capacity refusal is a before-launch refusal that the caller can relieve
by pressure parking (or by waiting, memory_wait) and retry.

Patches that read a version-pinned state from host (DJINN_TRANSIENT_PATCH_READ, the
parked probe) do not use this: they leave the state parked by design.
"""


def named_patch_states(directives, session_id):
    """The state ids this step's patches borrow from ``session_id``'s store entries."""
    names = set()
    for patch in (directives or {}).get("patch") or []:
        name = patch.get("state_id") if isinstance(patch, dict) else None
        if isinstance(name, str) and name and "value" not in patch and patch.get("session_id") == session_id:
            names.add(name)
    return sorted(names)


async def restore_named_states(session_id, names):
    """-> the store's transfer result, or None when nothing named is parked.

    The caller holds the GPU execution guard. Raises GpuReservationRejected before
    any copy when the named bytes do not fit. A name the session does not hold is
    left to the borrow, which refuses it typed (STATE_NOT_FOUND)."""
    if not names:
        return None
    import torch
    from .completion_safe_launch import run_completion_safe
    from .gpu_reservation import get_gpu_reservation_controller
    from .persistent_state_store import get_persistent_state_store
    store = get_persistent_state_store()
    sizer = getattr(store, "get_parked_size_bytes", None)
    if sizer is None:
        return None          # a store without parking (test doubles): nothing can be parked
    size = sizer(session_id, names)
    if not size:
        return None
    device = torch.device(getattr(store, "device", "cpu"))

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # As COMPUTE's persistent restore: no session_id, so these bytes never consume
    # the session's own next-turn guarantee (that is KV growth) and must keep every
    # guaranteed session covered (I3).
    with get_gpu_reservation_controller().reservation(
            phase="persistent_restore", required_bytes=0, persistent_bytes=size):
        return await run_completion_safe(lambda: store.restore_session(session_id, names), synchronize,
                                         cuda_device=device if device.type == "cuda" else None)
