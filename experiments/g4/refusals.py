"""One semantic refusal taxonomy for both arms. Harness code, counted in neither.

The arms raise different concrete exceptions for the same semantic refusal --
Djinn folds several distinct causes into `RegisteredTransitionError`, while the
baseline has a class per cause. Scoring the guarantee matrix on class *names*
would therefore compare vocabularies rather than behaviour.

Every classification is recorded in the artifact **alongside the raw exception
name and message**, so a reader can check the mapping rather than trust it. An
unmapped refusal is `other`, never silently folded into an expected class: a test
that expects `version_conflict` and receives `other` fails.
"""

from __future__ import annotations

VERSION_CONFLICT = "version_conflict"
EPOCH_FENCED = "epoch_fenced"
BOUND_EXCEEDED = "bound_exceeded"
IDENTITY_MISMATCH = "identity_mismatch"
UNSUPPORTED_STATE = "unsupported_state"
RECEIPT_COLLISION = "receipt_collision"
INJECTED_FAILURE = "injected_failure"
OTHER = "other"

# Arm R: one class per cause, so the map is exact.
_BY_CLASS = {
    "VersionConflict": VERSION_CONFLICT,
    "EpochFenced": EPOCH_FENCED,
    "BoundExceeded": BOUND_EXCEEDED,
    "IdentityMismatch": IDENTITY_MISMATCH,
    "UnsupportedState": UNSUPPORTED_STATE,
    # Arm D: the store's own classes.
    "StateVersionConflict": VERSION_CONFLICT,
    "StateTransitionCollision": RECEIPT_COLLISION,
    "StateOwnershipViolation": IDENTITY_MISMATCH,
    "InvalidContinuationBundle": BOUND_EXCEEDED,
    "UnsupportedTransition": UNSUPPORTED_STATE,
    "TransitionSchemaError": UNSUPPORTED_STATE,
    "TransitionNotRegistered": IDENTITY_MISMATCH,
    "TransitionIdentityConflict": IDENTITY_MISMATCH,
    "UnidentifiableTransition": UNSUPPORTED_STATE,
    # `torch.load(weights_only=True)` refusing a type outside its allowlist is a
    # closed-type-set refusal, which is what row 3 asserts.
    "UnpicklingError": UNSUPPORTED_STATE,
}

# Arm D folds several causes into RegisteredTransitionError; disambiguated by the
# message it raises with, matched against the substrings that appear in
# `djinn/server/registered_transition.py`.
_BY_MESSAGE = (
    ("injected failure before publication", INJECTED_FAILURE),
    ("but the request claims", IDENTITY_MISMATCH),
    ("expected_producer", IDENTITY_MISMATCH),
    ("was produced by transition", IDENTITY_MISMATCH),
    ("generators_consumed", UNSUPPORTED_STATE),
    ("over the", BOUND_EXCEEDED),
    ("nests deeper than", BOUND_EXCEEDED),
    ("is required", IDENTITY_MISMATCH),
    ("must name exactly", IDENTITY_MISMATCH),
)


def classify(error_name: str, message: str) -> str:
    if error_name in _BY_CLASS:
        return _BY_CLASS[error_name]
    lowered = (message or "").lower()
    for needle, semantic in _BY_MESSAGE:
        if needle in lowered:
            return semantic
    return OTHER
