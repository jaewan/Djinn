"""The oracle's comparator must be able to fail.

A reducer that returns PASS regardless of its inputs certifies nothing, and this
project has shipped several. Each guard below is exercised with an input that
must trip it.
"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from output_oracle import compare  # noqa: E402

REV = "ceea0a90ac0f6fae7c2c34bcb40477438c152546"
PROMPT = [11, 22, 33, 44, 55]          # non-periodic


def _ref(tmp, name, logits, ids, gpu_gib, top2_gap=5.0, prompt=None, rev=REV):
    p = tmp / name
    p.write_text(json.dumps({
        "revision": rev, "gpu_gib": gpu_gib,
        "prompt_ids": prompt or PROMPT, "prompt_period": len(prompt or PROMPT),
        "generated_ids": ids, "logits_last": logits,
        "argmax_last": int(max(range(len(logits)), key=lambda i: logits[i])),
        "top2_gap": top2_gap,
    }))
    return str(p)


def _dj(tmp, name, logits, ids, prompt=None, rev=REV):
    p = tmp / name
    p.write_text(json.dumps({
        "revision": rev, "prompt_ids": prompt or PROMPT,
        "prompt_period": len(prompt or PROMPT),
        "generated_ids": ids, "logits_last": logits,
        "argmax_last": int(max(range(len(logits)), key=lambda i: logits[i])),
    }))
    return str(p)


class _A:
    def __init__(self, ref_a, ref_b, djinn):
        self.ref_a, self.ref_b, self.djinn = ref_a, ref_b, djinn


def test_agreeing_arms_pass(tmp_path):
    a = _ref(tmp_path, "a.json", [1.0, 5.0, 2.0], [7, 8], 20)
    b = _ref(tmp_path, "b.json", [1.001, 5.001, 2.001], [7, 8], 10)
    d = _dj(tmp_path, "d.json", [1.002, 5.002, 2.002], [7, 8])
    assert compare(_A(a, b, d)) == 0


def test_sequence_mismatch_fails(tmp_path):
    a = _ref(tmp_path, "a.json", [1.0, 5.0, 2.0], [7, 8], 20)
    b = _ref(tmp_path, "b.json", [1.001, 5.001, 2.001], [7, 8], 10)
    d = _dj(tmp_path, "d.json", [1.002, 5.002, 2.002], [7, 9])   # differs
    assert compare(_A(a, b, d)) == 1


def test_logit_drift_beyond_reference_spread_fails(tmp_path):
    a = _ref(tmp_path, "a.json", [1.0, 5.0, 2.0], [7, 8], 20)
    b = _ref(tmp_path, "b.json", [1.001, 5.001, 2.001], [7, 8], 10)
    # ids still agree, but the values are far outside the reference spread
    d = _dj(tmp_path, "d.json", [1.9, 5.9, 2.9], [7, 8])
    assert compare(_A(a, b, d)) == 1


def test_unstable_reference_is_inconclusive_not_pass(tmp_path):
    a = _ref(tmp_path, "a.json", [1.0, 5.0, 2.0], [7, 8], 20)
    b = _ref(tmp_path, "b.json", [1.0, 5.0, 2.0], [7, 9], 10)    # refs disagree
    d = _dj(tmp_path, "d.json", [1.0, 5.0, 2.0], [7, 8])
    assert compare(_A(a, b, d)) == 2


def test_identical_reference_splits_abort(tmp_path):
    """Same split means the spread measures nothing, so it cannot set a tolerance."""
    a = _ref(tmp_path, "a.json", [1.0, 5.0, 2.0], [7, 8], 20)
    b = _ref(tmp_path, "b.json", [1.0, 5.0, 2.0], [7, 8], 20)
    d = _dj(tmp_path, "d.json", [1.0, 5.0, 2.0], [7, 8])
    assert compare(_A(a, b, d)) == 1


def test_periodic_prompt_aborts(tmp_path):
    cyc = [1, 2, 1, 2]
    a = _ref(tmp_path, "a.json", [1.0, 5.0], [7], 20, prompt=cyc)
    a_obj = json.loads(Path(a).read_text()); a_obj["prompt_period"] = 2
    Path(a).write_text(json.dumps(a_obj))
    b = _ref(tmp_path, "b.json", [1.0, 5.0], [7], 10, prompt=cyc)
    d = _dj(tmp_path, "d.json", [1.0, 5.0], [7], prompt=cyc)
    assert compare(_A(a, b, d)) == 1


def test_revision_mismatch_aborts(tmp_path):
    a = _ref(tmp_path, "a.json", [1.0, 5.0], [7], 20)
    b = _ref(tmp_path, "b.json", [1.0, 5.0], [7], 10)
    d = _dj(tmp_path, "d.json", [1.0, 5.0], [7], rev="deadbeef")
    assert compare(_A(a, b, d)) == 1


def test_different_input_ids_abort(tmp_path):
    a = _ref(tmp_path, "a.json", [1.0, 5.0], [7], 20)
    b = _ref(tmp_path, "b.json", [1.0, 5.0], [7], 10)
    d = _dj(tmp_path, "d.json", [1.0, 5.0], [7], prompt=[9, 9, 9])
    assert compare(_A(a, b, d)) == 1


def test_zero_reference_spread_requires_exact_equality(tmp_path):
    """A zero spread establishes no tolerance, so any difference must fail.

    Observed for real on opt-125m: Accelerate moves each layer to the GPU to
    compute it, so changing where weights REST leaves the kernels unchanged and
    both reference splits agree bitwise. The comparison must then be exact, and
    must not be reported as "within tolerance".
    """
    same = [1.0, 5.0, 2.0]
    a = _ref(tmp_path, "a.json", same, [7, 8], 20)
    b = _ref(tmp_path, "b.json", list(same), [7, 8], 10)
    near = _dj(tmp_path, "d.json", [1.0, 5.001, 2.0], [7, 8])   # tiny but nonzero
    assert compare(_A(a, b, near)) == 1

    exact = _dj(tmp_path, "d2.json", list(same), [7, 8])
    assert compare(_A(a, b, exact)) == 0
