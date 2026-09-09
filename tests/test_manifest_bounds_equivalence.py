"""The manifest bound-scan must refuse exactly what it refused before.

`check_manifest_bounds` was rewritten to locate structural bytes with a compiled
pattern instead of looping over every byte in Python, because at 1.235 ms on
40 KB it cost five times what parsing the same bytes costs — on a path whose
entire purpose is to be cheaper than parsing.

That is a security bound, so speed is not the acceptance criterion: *equivalence*
is. This file keeps the original byte-at-a-time implementation as a reference and
holds the fast one to it on adversarial and random input. Escaping is where a
rewrite like this goes wrong, so the escape cases are enumerated explicitly
rather than left to the random generator to stumble onto.
"""

from __future__ import annotations

import json
import random

import pytest

from djinn.core.continuation_bundle import InvalidContinuationBundle
from djinn.server.registered_transition import (
    MAX_MANIFEST_DEPTH,
    check_manifest_bounds,
)


def reference_check(manifest: bytes) -> None:
    """The original implementation, verbatim. The oracle, not a paraphrase."""
    depth = 0
    in_string = False
    escaped = False
    for byte in manifest:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:
                escaped = True
            elif byte == 0x22:
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
        elif byte in (0x7B, 0x5B):
            depth += 1
            if depth > MAX_MANIFEST_DEPTH:
                raise InvalidContinuationBundle(
                    f"continuation manifest nests deeper than {MAX_MANIFEST_DEPTH}"
                )
        elif byte in (0x7D, 0x5D):
            depth -= 1


def _outcome(fn, manifest: bytes) -> str:
    try:
        fn(manifest)
        return "accepted"
    except InvalidContinuationBundle as exc:
        return f"refused: {exc}"


def _assert_same(manifest: bytes) -> None:
    assert _outcome(check_manifest_bounds, manifest) == _outcome(reference_check, manifest), (
        f"divergence on {manifest[:120]!r}"
    )


ESCAPE_CASES = [
    rb'{"a":"b"}',
    rb'{"a":"\""}',                     # escaped quote must not close the string
    rb'{"a":"\\"}',                     # escaped backslash: the string DOES close
    rb'{"a":"\\\\"}',                   # two escaped backslashes
    rb'{"a":"\\\""}',                   # escaped backslash then escaped quote
    rb'{"a":"{{{{{{"}',                 # braces inside a string are not depth
    rb'{"a":"[[[[[["}',
    rb'{"a":"\\{"}',                    # closes, then a real brace follows
    rb'"\\',                            # truncated escape at end of input
    rb'"',                              # unterminated string
    rb'\\',                             # backslash outside a string is inert
    rb'{}[]{}[]',
    rb'',
    rb'}]}]',                           # negative depth is tolerated by both
    rb'{"\\\\":"\\\\"}',
    rb'""{{{"',                    # unicode escape, not a real quote
    # The cases that actually *decide* anything. Escape handling only changes an
    # outcome when it changes whether the depth limit is crossed, so each of
    # these pairs an escape with enough brackets to cross it. Without them the
    # corpus compares two scanners that both merely say "accepted".
    rb'"\"' + b"[" * (MAX_MANIFEST_DEPTH + 6),   # quote stays escaped: brackets are inside the string
    rb'"\\"' + b"[" * (MAX_MANIFEST_DEPTH + 6),  # backslash escaped, string closes: brackets count
    rb'{"k":"\"' + b"[" * (MAX_MANIFEST_DEPTH + 6) + rb'"}',
    rb'"\\\"' + b"[" * (MAX_MANIFEST_DEPTH + 6),
]


@pytest.mark.parametrize("manifest", ESCAPE_CASES)
def test_escape_handling_matches_the_reference(manifest):
    _assert_same(manifest)


def test_depth_limit_boundary_matches_exactly():
    for depth in (MAX_MANIFEST_DEPTH - 1, MAX_MANIFEST_DEPTH, MAX_MANIFEST_DEPTH + 1):
        _assert_same(b"[" * depth + b"]" * depth)
        _assert_same(b"{" * depth + b"}" * depth)
    # Depth restored below the limit, then climbed again: a scanner that failed
    # to decrement would refuse this and the reference does not.
    _assert_same((b"[" * 40 + b"]" * 40) * 4 + b"[" * 30)


def test_depth_inside_strings_is_not_counted():
    payload = b'"' + b"[" * (MAX_MANIFEST_DEPTH + 20) + b'"'
    _assert_same(payload)
    check_manifest_bounds(payload)  # and specifically: accepted


def test_a_real_manifest_is_accepted_and_matches():
    manifest = json.dumps(
        {
            "schema": "djinn.continuation/v2",
            "storages": [
                {"storage_id": f"s{i}", "nbytes": 2048, "sha256": "a" * 64}
                for i in range(120)
            ],
            "tensors": [
                {"name": f'be"am.{i}\\x', "shape": [1, 1, 640]} for i in range(120)
            ],
        },
        separators=(",", ":"),
    ).encode()
    _assert_same(manifest)
    check_manifest_bounds(manifest)


@pytest.mark.parametrize("seed", range(40))
def test_random_bytes_match_the_reference(seed):
    rng = random.Random(seed)
    # Heavily biased toward the six bytes that matter, so the random search
    # actually explores the state machine instead of mostly filler.
    alphabet = b'"\\{}[]' * 6 + b'abc, :0189\n\t\x00\xff'
    manifest = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 400)))
    _assert_same(manifest)


@pytest.mark.parametrize("seed", range(20))
def test_random_nested_json_matches_the_reference(seed):
    """Structurally valid JSON, since that is what the real input looks like."""
    rng = random.Random(1000 + seed)

    def build(depth):
        if depth <= 0 or rng.random() < 0.3:
            return rng.choice([1, "x", 'quote:" brace:{ back:\\', None, True])
        if rng.random() < 0.5:
            return [build(depth - 1) for _ in range(rng.randint(0, 3))]
        return {f"k{i}": build(depth - 1) for i in range(rng.randint(0, 3))}

    _assert_same(json.dumps(build(rng.randint(1, 70))).encode())


def _scanner_ignoring_escapes(manifest: bytes) -> None:
    """A plausible wrong rewrite: structural scan that forgets `\\` escapes."""
    depth = 0
    in_string = False
    for byte in manifest:
        if in_string:
            if byte == 0x22:
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
        elif byte in (0x7B, 0x5B):
            depth += 1
            if depth > MAX_MANIFEST_DEPTH:
                raise InvalidContinuationBundle(
                    f"continuation manifest nests deeper than {MAX_MANIFEST_DEPTH}"
                )
        elif byte in (0x7D, 0x5D):
            depth -= 1


def test_the_corpus_actually_detects_a_planted_defect():
    """Non-vacuity. A differential test that cannot fail proves nothing.

    Escape handling is the one thing this rewrite could plausibly get wrong, so
    a scanner that drops it must be caught by the corpus above. If this ever
    stops failing, the corpus has lost its teeth and the equivalence claim
    above is worth nothing.
    """
    divergences = [
        case for case in ESCAPE_CASES
        if _outcome(_scanner_ignoring_escapes, case) != _outcome(reference_check, case)
    ]
    assert divergences, "the escape corpus no longer distinguishes a broken scanner"


def test_non_bytes_is_still_refused():
    with pytest.raises(InvalidContinuationBundle, match="must be bytes"):
        check_manifest_bounds("a string")
