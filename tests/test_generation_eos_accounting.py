"""EOS stopping and accounting, driven through the production decode loop.

Every test calls `hybrid_executor.run_generation_loop`, which is the function
`execute_with_lazy_outputs` calls. An earlier version of this file ran a copied
loop and asserted on bytecode constants; neither is behavioural evidence, and
both were removed when the loop was extracted so the real path could be driven.

Pilot configuration exercised here: batch size one, greedy decoding, stopping
opt-in. Length-cap termination and EOS termination are asserted as distinct
outcomes -- neither on its own means the answer is correct.

Weight-loading is confined to `RealModelParity`, which is skipped unless
DJINN_TEST_LOAD_MODEL=1, pinned to a local revision, and offline.
"""
from __future__ import annotations

import os
import types
import unittest

import torch

from djinn.server.hybrid_executor import run_generation_loop


class Scripted(torch.nn.Module):
    """Emits a fixed token script; deterministic, no weights, no device sync."""

    def __init__(self, script, eos=2, vocab=64, declare_eos=True):
        super().__init__()
        self.script, self.eos, self.vocab, self.calls = list(script), eos, vocab, 0
        cfg_eos = eos if declare_eos else None
        self.generation_config = types.SimpleNamespace(eos_token_id=cfg_eos)
        self.config = types.SimpleNamespace(eos_token_id=cfg_eos)
        self.device = torch.device("cpu")

    def forward(self, input_ids=None, past_key_values=None, use_cache=True,
                return_dict=True, **kw):
        tok = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        seen = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
        logits = torch.full((input_ids.shape[0], 1, self.vocab), -10.0)
        logits[:, :, tok] = 10.0
        nxt = seen + input_ids.shape[1]
        return types.SimpleNamespace(
            logits=logits, past_key_values=((torch.zeros(1, 1, nxt, 1),),))

    def generate(self, *a, **k):
        raise AssertionError("production must use the forward loop")


def run(model, **params):
    params.setdefault("max_new_tokens", 8)
    return run_generation_loop(model, {"input_ids": torch.tensor([[1]])}, params)


class StoppingDisabled(unittest.TestCase):
    """Legacy default: run to the cap regardless of EOS."""

    def test_runs_to_cap_and_reports_the_cap_reason(self):
        out = run(Scripted([5, 5, 2, 7, 7, 7, 7, 7]), max_new_tokens=8)
        self.assertEqual(out["generated_token_count"], 8)
        self.assertEqual(out["requested_new_tokens"], 8)
        self.assertEqual(out["stop_reason"], "max_new_tokens")

    def test_eos_is_still_observed(self):
        out = run(Scripted([5, 5, 2, 7, 7, 7, 7, 7]), max_new_tokens=8)
        self.assertEqual(out["eos_position"], 2,
                         "EOS must be visible even when it does not stop the loop")
        self.assertIs(out["stop_on_eos"], False)


class StoppingEnabled(unittest.TestCase):
    def test_stops_at_eos_and_keeps_the_eos_token(self):
        out = run(Scripted([5, 5, 2, 7, 7]), max_new_tokens=8, stop_on_eos=True)
        self.assertEqual(out["stop_reason"], "eos")
        self.assertEqual(out["generated_token_count"], 3)
        self.assertEqual(out["generated_ids"].reshape(-1).tolist(), [5, 5, 2])
        self.assertEqual(out["eos_position"], 2)

    def test_length_cap_is_a_distinct_outcome_from_eos(self):
        out = run(Scripted([5] * 8), max_new_tokens=4, stop_on_eos=True)
        self.assertEqual(out["stop_reason"], "max_new_tokens")
        self.assertIsNone(out["eos_position"])
        self.assertEqual(out["generated_token_count"], 4)

    def test_multiple_configured_eos_ids(self):
        m = Scripted([5, 9, 7], eos=2)
        out = run(m, max_new_tokens=8, stop_on_eos=True, eos_token_id=[2, 9])
        self.assertEqual(out["stop_reason"], "eos")
        self.assertEqual(out["generated_ids"].reshape(-1).tolist(), [5, 9])
        self.assertEqual(out["eos_token_ids"], [2, 9])

    def test_eos_as_the_very_first_token(self):
        out = run(Scripted([2, 5, 5]), max_new_tokens=8, stop_on_eos=True)
        self.assertEqual(out["generated_token_count"], 1)
        self.assertEqual(out["eos_position"], 0)


class InvalidInputs(unittest.TestCase):
    def test_missing_eos_configuration_refuses_to_stop(self):
        m = Scripted([5, 5], declare_eos=False)
        with self.assertRaisesRegex(ValueError, "no EOS id is configured"):
            run(m, max_new_tokens=4, stop_on_eos=True)

    def test_missing_eos_configuration_is_fine_when_not_stopping(self):
        out = run(Scripted([5, 5], declare_eos=False), max_new_tokens=3)
        self.assertEqual(out["stop_reason"], "max_new_tokens")
        self.assertIsNone(out["eos_position"])
        self.assertEqual(out["eos_token_ids"], [])

    def test_missing_input_ids(self):
        with self.assertRaisesRegex(ValueError, "input_ids required"):
            run_generation_loop(Scripted([5]), {}, {"max_new_tokens": 2})

    def test_non_positive_token_budget(self):
        for bad in (0, -1, 2.5, None):
            with self.assertRaises(ValueError):
                run(Scripted([5]), max_new_tokens=bad)


class CachePendingBoundary(unittest.TestCase):
    """The contract the continuation depends on."""

    def test_last_generated_token_is_pending_not_cached(self):
        out = run(Scripted([5, 6, 7]), max_new_tokens=3)
        self.assertEqual(out["generated_ids"].reshape(-1).tolist(), [5, 6, 7])
        self.assertEqual(out["pending_suffix"].reshape(-1).tolist(), [7])
        self.assertEqual(out["cached_generated_tokens"], 2)

    def test_single_token_visit_caches_none_of_it(self):
        out = run(Scripted([5]), max_new_tokens=1)
        self.assertEqual(out["pending_suffix"].reshape(-1).tolist(), [5])
        self.assertEqual(out["cached_generated_tokens"], 0)

    def test_pending_holds_after_early_eos(self):
        out = run(Scripted([5, 2]), max_new_tokens=8, stop_on_eos=True)
        self.assertEqual(out["pending_suffix"].reshape(-1).tolist(), [2],
                         "EOS itself can be the pending token")
        self.assertEqual(out["cached_generated_tokens"], 1)

    def test_reported_cache_length_matches_the_returned_kv(self):
        """cached_generated_tokens must agree with the actual KV, not be assumed."""
        model = Scripted([5, 6, 7, 8])
        out = run_generation_loop(model, {"input_ids": torch.tensor([[1, 2, 3]])},
                                  {"max_new_tokens": 4})
        kv_len = out["past_key_values"][0][0].shape[-2]
        prompt_len = 3
        self.assertEqual(kv_len, prompt_len + out["cached_generated_tokens"])
        self.assertEqual(kv_len, prompt_len + 4 - 1)


@unittest.skipUnless(os.environ.get("DJINN_TEST_LOAD_MODEL") == "1",
                     "loads weights; set DJINN_TEST_LOAD_MODEL=1")
class RealModelParity(unittest.TestCase):
    """Real weights, local revision, offline. Explicitly invoked only."""

    MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    REV = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoModelForCausalLM
        cls.model = AutoModelForCausalLM.from_pretrained(
            cls.MODEL, revision=cls.REV, torch_dtype=torch.float32,
            local_files_only=True).eval()

    def test_early_stopping_actually_triggers_before_the_cap(self):
        """Without this assertion the comparison never exercises early stopping."""
        prompt = torch.tensor([[1, 15043, 3186, 29889, 1128, 526, 366]])
        observed = run_generation_loop(
            self.model, {"input_ids": prompt}, {"max_new_tokens": 12})
        eos_at = observed["eos_position"]
        self.assertIsNotNone(eos_at, "fixture must reach EOS to test stopping")
        self.assertLess(eos_at, 11, "EOS must precede the cap, or nothing stops")

        stopped = run_generation_loop(
            self.model, {"input_ids": prompt},
            {"max_new_tokens": 12, "stop_on_eos": True})
        self.assertEqual(stopped["stop_reason"], "eos")
        self.assertEqual(stopped["generated_token_count"], eos_at + 1)
        self.assertEqual(
            stopped["generated_ids"].reshape(-1).tolist(),
            observed["generated_ids"].reshape(-1).tolist()[:eos_at + 1],
            "stopping must truncate the same sequence, not change it")

    def test_boundary_holds_on_real_weights(self):
        prompt = torch.tensor([[1, 15043, 3186, 29889, 1128, 526, 366]])
        out = run_generation_loop(self.model, {"input_ids": prompt},
                                  {"max_new_tokens": 3})
        kv_len = out["past_key_values"][0][0].shape[-2]
        self.assertEqual(kv_len, prompt.shape[1] + 2)
        self.assertEqual(out["cached_generated_tokens"], 2)
        self.assertEqual(out["pending_suffix"].reshape(-1).tolist(),
                         out["generated_ids"].reshape(-1).tolist()[-1:])


if __name__ == "__main__":
    unittest.main()
