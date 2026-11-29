"""Evaluation-only online mask reuse, not a generic remote-tensor cache.

Valid only for this fixed-geometry, deterministic mask constructor and admitted
read-only consumers. The previous key comes from an actually observed selection,
never the oracle, a future turn, or a previously released handle.
"""

POLICIES = ("replace", "reuse_unchanged")


def update_binding(session, current, previous_selection, selection, make_mask, policy):
    if policy not in POLICIES:
        raise ValueError("unknown binding policy")
    key = tuple(tuple(site) for site in selection)
    if policy == "reuse_unchanged" and previous_selection is not None and key == previous_selection:
        return current, previous_selection, False
    replacement = session.tensor(make_mask())
    session.release(current)
    # On either failure, the caller's binding/key are not advanced. The existing
    # session close/ambiguity contract remains the cleanup authority.
    return replacement, key, True
