"""A pinned checkpoint revision must reach the fingerprint.

`_get_hf_revision` resolved identity by calling `huggingface_hub.model_info`,
which asks "what is main right now?" rather than "which commit produced these
weights". Offline -- or under HF_HUB_OFFLINE, which is how the capacity runs
execute -- that call raises and the revision silently became 'main', even when
the caller had pinned an explicit commit to `from_pretrained`. The OPT-30B
capacity run was launched against a pinned commit and still logged:

    Fingerprint for facebook/opt-30b uses an unresolved 'main' revision

so its identity rested on architecture + parameter signature alone, not weight
content. Two checkpoints with identical shapes and dtypes but different values
would share a fingerprint.

The revision the model was LOADED at is recorded on the model itself, by the
ghost metadata and by transformers' own `config._commit_hash`. Those are
preferred, and the network lookup is now the fallback rather than the source.
"""
import torch.nn as nn

from djinn.core.fingerprint_policy import FingerprintPolicy

PINNED = "ceea0a90ac0f6fae7c2c34bcb40477438c152546"


class _Bare(nn.Module):
    pass


class _WithCommitHash(nn.Module):
    def __init__(self, commit):
        super().__init__()
        self.config = type("C", (), {"_commit_hash": commit})()


def _ghost(revision):
    m = _Bare()
    m._djinn_ghost_metadata = {"ghost": True, "revision": revision}
    return m


def test_ghost_pinned_revision_is_used():
    policy = FingerprintPolicy()
    assert policy._get_hf_revision("facebook/opt-30b", _ghost(PINNED)) == PINNED


def test_commit_hash_is_used_for_the_eager_path():
    policy = FingerprintPolicy()
    got = policy._get_hf_revision("facebook/opt-30b", _WithCommitHash(PINNED))
    assert got == PINNED


def test_pinned_revision_survives_an_unavailable_hub():
    """The exact failure: offline lookup must not downgrade a pinned commit."""
    import djinn.core.fingerprint_policy as fp

    policy = fp.FingerprintPolicy()
    import builtins
    real_import = builtins.__import__

    def _no_hub(name, *a, **k):
        if name == "huggingface_hub":
            raise ImportError("offline")
        return real_import(name, *a, **k)

    builtins.__import__ = _no_hub
    try:
        assert policy._get_hf_revision("facebook/opt-30b", _ghost(PINNED)) == PINNED
        # and with nothing recorded, it is honestly unresolved
        assert policy._get_hf_revision("facebook/opt-30b", _Bare()) == "main"
    finally:
        builtins.__import__ = real_import


def test_blank_revision_does_not_masquerade_as_pinned():
    policy = FingerprintPolicy()
    assert policy._get_hf_revision("facebook/opt-30b", _ghost("   ")) != "   "
