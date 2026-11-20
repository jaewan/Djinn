"""Content-addressed weight sharing in the worker's Text Segment.

History: this module was written to pin a demonstrated cross-tenant aliasing bug.
``ModelCacheV23.register_model`` keyed the shared Text Segment by ``model_id``
while keying model objects by ``fingerprint`` -- two identities for one object --
so a second registration under one public name found the weights "already loaded",
discarded its own ``state_dict``, and had its parameters rebound to the *first*
model's views. Two tenants asking for two different checkpoints of one name both
received the first one's weights. The census decision point
``model_text_registration`` had flagged the risk ("audit model-id/content keys")
and its probe had recorded it as fact;
``tests/test_asplos_m0_checkpoint_identity_gpu.py`` demonstrated it end to end
against the production worker with two real ``distilgpt2`` revisions.

Fixed in two steps, and this docstring previously described only the first, with the
same overclaim the red-team review later retracted elsewhere:

1. the Text Segment key became **content-addressed** -- a digest of the stored
   ``state_dict`` and nothing else, so identical content shares one copy whichever
   fingerprint, tenant or public name registered it;
2. that alone was **not sufficient**. Execution addresses a model by fingerprint
   alone, and ``register_model`` returned early on a fingerprint hit before
   considering content, so two different contents sharing one fingerprint -- the
   unpinned-revision case a ghost cannot distinguish -- still aliased. A conflicting
   registration is now **refused**, because one fingerprint can address one content
   and the only alternative is serving somebody the wrong weights.

These tests cover both directions, because a fix that stopped the aliasing by
never sharing would be a regression: sharing is what the Text Segment is for.

They run on CPU against a real ``TextSegment`` with a small capacity, so the
mechanism under test is the production one while the test stays independent of
GPU availability and of the per-device VMU singleton. ``torch.cuda.is_available``
is patched off for the same reason the audit probe patches it: ``register_model``
otherwise queries free VRAM to decide on ring-buffer streaming.
"""

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from djinn.backend.runtime.unified_vmu import TextSegment
from djinn.server.model_cache_v23 import ModelCacheV23

SEGMENT_CAPACITY = 1 << 20


class _Tiny(nn.Module):
    """Two instances differing only in weight values -- same shapes, same dtype."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.lin.weight.fill_(value)


class _WithBuffers(nn.Module):
    """Persistent and non-persistent buffers, which take different paths."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4, bias=True)
        self.register_buffer("kept", torch.full((3,), value))
        self.register_buffer("transient", torch.full((2,), value), persistent=False)
        with torch.no_grad():
            self.lin.weight.fill_(value)


class _LocalVMU:
    """A VMU exposing exactly the Text Segment surface the cache uses."""

    def __init__(self, capacity: int = SEGMENT_CAPACITY) -> None:
        self.device = torch.device("cpu")
        self.text_segment = TextSegment(capacity, self.device)

    def load_model_to_text(self, model_id, state_dict):
        return self.text_segment.load_model_weights(model_id, state_dict)

    def unload_model_from_text(self, model_id):
        return self.text_segment.unload_model(model_id)


@pytest.fixture
def cache():
    instance = ModelCacheV23(_LocalVMU())
    # Every registration below goes through the standard Text Segment path.
    with patch("torch.cuda.is_available", return_value=False):
        yield instance


def test_two_fingerprints_under_one_model_id_keep_their_own_weights(cache):
    """The regression: distinct fingerprints must never share weight storage."""
    first = _Tiny(1.0)
    second = _Tiny(7.0)

    # The collision requirement 8 describes: one public name, two contents.
    assert cache.register_model("fingerprint-A", first, "one-public-name") is True
    assert cache.register_model("fingerprint-B", second, "one-public-name") is True

    served_a = cache.get_model("fingerprint-A")
    served_b = cache.get_model("fingerprint-B")

    assert float(served_a.lin.weight[0, 0]) == 1.0
    assert float(served_b.lin.weight[0, 0]) == 7.0, (
        "second registration was served the first model's weights"
    )
    # data_ptr, not untyped_storage: the segment is one slab, so two disjoint
    # entries legitimately share a storage object and only the offset separates
    # them. That is why the audit probe's storage-identity field is not a general
    # aliasing signal.
    assert served_a.lin.weight.data_ptr() != served_b.lin.weight.data_ptr()


def test_same_fingerprint_different_content_is_refused_not_aliased(cache):
    """The residual case no client-side signal can separate.

    One public name, an unpinned revision, identical architecture, shapes and
    dtypes, different weight values: the *fingerprints agree*. Content-addressing
    the Text Segment does not fix this on its own, because execution looks a model
    up by fingerprint alone -- so the early "already in cache" return handed the
    second tenant the first one's weights, which is the original defect surviving
    inside the repair.

    An earlier version of this test called ``unregister_model`` first, which is
    precisely the path that avoids the bug: it asserted a property the code did not
    have. One fingerprint can address only one content, so the honest behaviour is
    to refuse the conflicting registration rather than silently serve either.
    """
    assert cache.register_model("same-fingerprint", _Tiny(2.0), "one-name") is True

    # Different weights, same fingerprint: must be refused, loudly.
    assert cache.register_model("same-fingerprint", _Tiny(5.0), "one-name") is False

    # And the first tenant is untouched -- a refusal must not corrupt what is
    # already cached.
    assert float(cache.get_model("same-fingerprint").lin.weight[0, 0]) == 2.0
    assert cache.stats()["cached_models"] == 1


def test_re_registering_identical_content_is_idempotent(cache):
    """The refusal above must not fire for the ordinary repeat registration.

    A second client using the same model registers the same fingerprint with the
    same weights. That has to keep succeeding, or every shared model breaks on its
    second tenant.
    """
    assert cache.register_model("fp", _Tiny(4.0), "one-name") is True
    assert cache.register_model("fp", _Tiny(4.0), "one-name") is True
    assert float(cache.get_model("fp").lin.weight[0, 0]) == 4.0
    assert cache.stats()["cached_models"] == 1


def test_content_conflict_is_resolvable_by_dropping_the_holder(cache):
    """The refusal is not a permanent wedge: releasing the fingerprint frees it."""
    assert cache.register_model("fp", _Tiny(2.0), "one-name") is True
    assert cache.register_model("fp", _Tiny(5.0), "one-name") is False
    assert cache.unregister_model("fp") is True
    assert cache.register_model("fp", _Tiny(5.0), "one-name") is True
    assert float(cache.get_model("fp").lin.weight[0, 0]) == 5.0


def test_identical_content_is_shared_not_duplicated(cache):
    """The intended reuse, which the fix must not throw away.

    Two tenants running the same model should hold one copy of its weights. This
    is the whole purpose of the Text Segment, so a fix that stopped aliasing by
    never sharing would be a regression rather than a repair.
    """
    assert cache.register_model("tenant-1", _Tiny(3.0), "shared-public-name") is True
    assert cache.register_model("tenant-2", _Tiny(3.0), "shared-public-name") is True

    served_1 = cache.get_model("tenant-1")
    served_2 = cache.get_model("tenant-2")

    assert torch.equal(served_1.lin.weight, served_2.lin.weight)
    assert float(served_2.lin.weight[0, 0]) == 3.0
    # Identical content, so one copy: verified by storage identity rather than by
    # value agreement, which duplication would also satisfy.
    assert served_1.lin.weight.data_ptr() == served_2.lin.weight.data_ptr()

    stats = cache.stats()
    assert stats["cached_models"] == 2, stats
    assert stats["text_entries"] == 1, stats
    assert stats["shared_entries"] == 1, stats


def test_sample_mode_never_shares(monkeypatch):
    """A sampled digest must not decide sharing, even for identical content.

    ``sample`` reads a bounded window per tensor, so by construction there exist
    differing checkpoints it cannot distinguish -- ``test_asplos_m0_weight_digest``
    asserts exactly that. If such a digest keyed the segment, two checkpoints
    differing only outside the sampled windows would silently share one copy and one
    tenant would compute on another's weights with registration reporting success.
    Salting the offsets closed forgery; it does nothing about collision.

    So the mode gives up deduplication rather than correctness: identical content
    registered twice gets two entries. That is the cost of the mode, and it is
    asserted here so nobody later "optimises" it back into a shared key.
    """
    monkeypatch.setenv("DJINN_TEXT_SEGMENT_DIGEST", "sample")
    instance = ModelCacheV23(_LocalVMU())
    with patch("torch.cuda.is_available", return_value=False):
        assert instance.register_model("a", _Tiny(3.0), "one-name") is True
        assert instance.register_model("b", _Tiny(3.0), "one-name") is True

    stats = instance.stats()
    assert stats["digest_mode"] == "sample", stats
    # Identical content, yet deliberately NOT shared.
    assert stats["text_entries"] == 2, stats
    assert stats["shared_entries"] == 0, stats
    assert (
        instance.get_model("a").lin.weight.data_ptr()
        != instance.get_model("b").lin.weight.data_ptr()
    )
    # Values still correct in both, which is the property that matters.
    assert float(instance.get_model("a").lin.weight[0, 0]) == 3.0
    assert float(instance.get_model("b").lin.weight[0, 0]) == 3.0


def test_full_mode_is_the_default_so_sharing_is_on_by_default(monkeypatch):
    """Correctness-preserving dedup must be what an operator gets without asking."""
    monkeypatch.delenv("DJINN_TEXT_SEGMENT_DIGEST", raising=False)
    instance = ModelCacheV23(_LocalVMU())
    with patch("torch.cuda.is_available", return_value=False):
        assert instance.register_model("a", _Tiny(5.0), "n") is True
        assert instance.register_model("b", _Tiny(5.0), "n") is True
    stats = instance.stats()
    assert stats["digest_mode"] == "full_tree", stats
    assert stats["text_entries"] == 1, stats


def test_distinct_content_allocates_distinct_entries(cache):
    """The accounting counterpart: different content must cost two entries."""
    assert cache.register_model("a", _Tiny(1.0), "one-name") is True
    assert cache.register_model("b", _Tiny(2.0), "one-name") is True

    stats = cache.stats()
    assert stats["text_entries"] == 2, stats
    assert stats["shared_entries"] == 0, stats


def test_sharing_holds_across_different_public_names(cache):
    """The name is a label, not an identity, in both directions.

    Identical content registered under two different public names must still share,
    which the old model-id key could not express.
    """
    assert cache.register_model("x", _Tiny(9.0), "name-one") is True
    assert cache.register_model("y", _Tiny(9.0), "name-two") is True

    assert cache.stats()["text_entries"] == 1, cache.stats()
    assert (
        cache.get_model("x").lin.weight.data_ptr()
        == cache.get_model("y").lin.weight.data_ptr()
    )


def test_persistent_and_non_persistent_buffers_are_both_handled(cache):
    """Non-persistent buffers are absent from state_dict, so they are not shared."""
    model = _WithBuffers(4.0)
    assert cache.register_model("buffers", model, "with-buffers") is True

    served = cache.get_model("buffers")
    assert float(served.kept[0]) == 4.0
    assert float(served.transient[0]) == 4.0
    # The persistent buffer is Text-backed; the non-persistent one is not, and must
    # not have been left unbacked or dropped.
    assert served.kept.data_ptr() != served.transient.data_ptr()


def test_two_models_with_buffers_do_not_share_buffer_values(cache):
    """Buffers aliased too, and the probe recorded that separately."""
    assert cache.register_model("bf-a", _WithBuffers(1.0), "one-name") is True
    assert cache.register_model("bf-b", _WithBuffers(2.0), "one-name") is True

    assert float(cache.get_model("bf-a").kept[0]) == 1.0
    assert float(cache.get_model("bf-b").kept[0]) == 2.0


class _TiedWeights(nn.Module):
    """Weight tying, as every causal LM with tie_word_embeddings does it."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.embed = nn.Embedding(6, 4)
        self.head = nn.Linear(4, 6, bias=False)
        with torch.no_grad():
            self.embed.weight.fill_(value)
        # One Parameter object under two names, which is what makes this the case
        # named_parameters() hides by default.
        self.head.weight = self.embed.weight


def test_tied_weights_register_successfully(cache):
    """A tied alias is in state_dict but not in the default parameter listing.

    ``named_parameters()`` deduplicates by object, so ``head.weight`` never appears
    while ``state_dict()`` contains it. Validating views against the deduplicated
    listing therefore rejected every tied model -- which is most causal LMs,
    distilgpt2 included -- as having an unresolvable view. Caught by an end-to-end
    run refusing to register distilgpt2 at all.
    """
    model = _TiedWeights(2.0)
    assert "head.weight" in model.state_dict()
    assert "head.weight" not in dict(model.named_parameters())

    assert cache.register_model("tied", model, "tied-model") is True
    served = cache.get_model("tied")
    assert float(served.embed.weight[0, 0]) == 2.0
    assert float(served.head.weight[0, 0]) == 2.0
    # The tie must survive rebinding: still one object, so still one weight.
    assert served.head.weight is served.embed.weight


def test_tied_models_with_different_content_do_not_alias(cache):
    """The aliasing property must hold for tied models too."""
    assert cache.register_model("tied-a", _TiedWeights(1.0), "one-name") is True
    assert cache.register_model("tied-b", _TiedWeights(3.0), "one-name") is True

    assert float(cache.get_model("tied-a").head.weight[0, 0]) == 1.0
    assert float(cache.get_model("tied-b").head.weight[0, 0]) == 3.0


class _DedupTextVMU(_LocalVMU):
    """A Text Segment that stores one copy per distinct tensor.

    Forward compatibility for the in-flight tied-weight de-duplication in
    ``unified_vmu``: with tying, one object appears under several ``state_dict``
    keys and the segment currently allocates and copies for each, so distilgpt2's
    50257x768 embedding is stored twice. A de-duplicating segment yields
    ``param_views`` for only the canonical name.
    """

    def load_model_to_text(self, model_id, state_dict):
        seen = {}
        deduped = {}
        for name, tensor in state_dict.items():
            key = tensor.data_ptr()
            if key in seen:
                continue
            seen[key] = name
            deduped[name] = tensor
        self.dropped_aliases = len(state_dict) - len(deduped)
        return self.text_segment.load_model_weights(model_id, deduped)


def test_tied_weights_survive_a_deduplicating_text_segment():
    """Coverage must be judged by object, not by name.

    Validating ``required - set(param_views)`` by name refuses every tied model the
    moment the segment de-duplicates, complaining that the alias would be unbacked
    when it is in fact backed through the same object. Since most causal LMs tie
    their embedding, that would reject nearly everything -- so this is pinned
    before the de-duplication lands rather than discovered by it.
    """
    vmu = _DedupTextVMU()
    cache = ModelCacheV23(vmu)
    model = _TiedWeights(2.0)
    with patch("torch.cuda.is_available", return_value=False):
        assert cache.register_model("tied", model, "tied-model") is True

    assert vmu.dropped_aliases == 1, "the double-store was not exercised"
    served = cache.get_model("tied")
    assert float(served.head.weight[0, 0]) == 2.0
    assert float(served.embed.weight[0, 0]) == 2.0
    # One object, so the tie survives and the alias reads the shared copy.
    assert served.head.weight is served.embed.weight


def test_a_genuinely_unbacked_weight_is_still_refused():
    """The object-identity check must not become a blanket pass.

    Dropping a view for a tensor that is *not* an alias of anything must still be
    caught, or the coverage check stops meaning anything.
    """

    class _DropOneVMU(_LocalVMU):
        def load_model_to_text(self, model_id, state_dict):
            trimmed = {k: v for k, v in state_dict.items() if k != "lin.bias"}
            return self.text_segment.load_model_weights(model_id, trimmed)

    cache = ModelCacheV23(_DropOneVMU())
    with patch("torch.cuda.is_available", return_value=False):
        assert cache.register_model("dropped", _WithBuffers(1.0), "n") is False
    assert cache.get_model("dropped") is None


def test_unregister_releases_the_shared_entry(cache):
    """A cache that forgets a model without releasing leaks the Text Segment."""
    assert cache.register_model("only", _Tiny(1.0), "one-name") is True
    assert cache.stats()["text_entries"] == 1

    assert cache.unregister_model("only") is True
    assert cache.get_model("only") is None
    assert cache.stats()["text_entries"] == 0
    assert cache.unregister_model("only") is False


def test_shared_entry_survives_until_the_last_holder_releases(cache):
    """Reference counting: dropping one sharer must not break the other."""
    assert cache.register_model("holder-1", _Tiny(6.0), "one-name") is True
    assert cache.register_model("holder-2", _Tiny(6.0), "one-name") is True

    assert cache.unregister_model("holder-1") is True
    survivor = cache.get_model("holder-2")
    assert torch.equal(survivor.lin.weight, torch.full((4, 4), 6.0))


def test_clear_releases_every_reference(cache):
    """`clear` used to drop the model map while leaving entries refcounted forever.

    Scope, stated precisely: this covers the *reference* accounting, so a later
    identical registration re-shares rather than double counting. Whether the slab
    bytes come back is a separate property, covered by
    ``test_clear_does_not_reclaim_slab_bytes`` -- they intentionally do not, because
    ``TextSegment`` is bump-only (slab reclamation was reverted as use-after-free
    unsafe, review finding 3.1).

    An even earlier version of this test asserted that a later registration succeeds
    and called that reclamation; it passed because of spare capacity, not because
    anything had been freed. Keeping the two properties in separate tests is what
    made the difference visible.
    """
    assert cache.register_model("x", _Tiny(1.0), "n") is True
    assert cache.register_model("y", _Tiny(2.0), "n") is True
    assert cache.stats()["text_entries"] == 2

    cache.clear()
    assert cache.stats()["cached_models"] == 0
    assert cache.stats()["text_entries"] == 0
    assert cache.get_model("x") is None


def test_clear_does_not_reclaim_slab_bytes():
    """TextSegment is bump-only: unload/clear drop the cache entries but do NOT
    free the slab region, so register/clear churn eventually exhausts a small
    segment. This is the deliberate, benign leak -- slab reclamation was reverted
    (review finding 3.1) because reusing a region while a holder still views it is
    a use-after-free. When sound weakref-gated reclamation lands, flip this test.
    """
    attempts = 500
    cache = ModelCacheV23(_LocalVMU(capacity=8 * 1024))
    cycles = 0
    with patch("torch.cuda.is_available", return_value=False):
        for index in range(attempts):
            if not cache.register_model(f"fp{index}", _Tiny(1.0), "n"):
                break
            cache.clear()
            cycles += 1
    assert cycles < attempts, (
        "bump-only segment should exhaust under register/clear churn; if this now "
        "runs forever, reclamation was reintroduced -- check it is use-after-free "
        "safe (finding 3.1)."
    )


def test_registering_twice_is_idempotent_and_reports_success(cache):
    model = _Tiny(1.0)
    assert cache.register_model("same", model, "n") is True
    assert cache.register_model("same", model, "n") is True
    assert cache.stats()["cached_models"] == 1


def test_a_model_whose_weights_cannot_be_bound_is_refused(cache):
    """Failure must be reported, not cached half-bound.

    ``register_model`` returning None was how a refused registration reached the
    client as success and resurfaced as "not found in cache" one request later.
    """

    class _Unstateable(nn.Module):
        def state_dict(self, *args, **kwargs):
            raise RuntimeError("deliberate state_dict failure")

    assert cache.register_model("broken", _Unstateable(), "n") is False
    assert cache.get_model("broken") is None
    assert cache.stats()["cached_models"] == 0
