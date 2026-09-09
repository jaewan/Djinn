"""The public generation/continuation boundary: cache coverage, pending token,
option plumbing, and the response contract.

Every test here calls a function production calls. There are no mirrored decode
loops and no bytecode or string-presence checks; an earlier version of these
tests used both and neither is behavioural evidence.

The boundary being pinned, verified empirically on TinyLlama (prompt=7, G=3 ->
returned KV covers 9):

    visible transcript = prompt + y1..yG
    returned KV        = prompt + y1..y(G-1)
    pending, CLIENT-OWNED = [yG]

The decode loop feeds y_k back as the next input, so the final sampled token is
produced but never attended over. Resending only tool tokens loses yG; resending
all generated tokens duplicates y1..y(G-1).
"""
from __future__ import annotations

import types
import unittest

import torch

from djinn.server.hybrid_executor import (
    _resolve_eos_ids,
    eos_position_from_sequence,
)
from djinn.server.server import DjinnServer


def srv():
    return object.__new__(DjinnServer)


# --------------------------------------------------------------------- #
# 1. Option plumbing through the real normalizer
# --------------------------------------------------------------------- #
class QosGenerationOptions(unittest.TestCase):
    def _norm(self, request, extras=None):
        srv()._normalize_qos_metadata(request, extras or {})
        return request

    def test_eos_options_reach_the_executor(self):
        r = self._norm({"use_generate": True, "max_new_tokens": 8,
                        "stop_on_eos": True, "eos_token_id": [2, 32000]})
        gp = r["_generation_params"]
        self.assertTrue(gp["stop_on_eos"])
        self.assertEqual(gp["eos_token_id"], [2, 32000])

    def test_explicit_false_survives(self):
        """`extras.get(k) or request.get(k)` dropped every falsy value, so a
        client could not turn an option off -- only omit it."""
        r = self._norm({"use_generate": True, "max_new_tokens": 4,
                        "stop_on_eos": False, "do_sample": False, "top_k": 0})
        gp = r["_generation_params"]
        self.assertIn("stop_on_eos", gp)
        self.assertIs(gp["stop_on_eos"], False)
        self.assertIs(gp["do_sample"], False)
        self.assertEqual(gp["top_k"], 0)

    def test_extras_take_precedence_over_request(self):
        r = self._norm({"use_generate": True, "max_new_tokens": 4, "stop_on_eos": False},
                       {"stop_on_eos": True})
        self.assertIs(r["_generation_params"]["stop_on_eos"], True)

    def test_no_generation_params_without_use_generate(self):
        r = self._norm({"stop_on_eos": True, "max_new_tokens": 4})
        self.assertNotIn("_generation_params", r)

    def test_generation_response_flag_is_normalized(self):
        self.assertIs(self._norm({"generation_response": True})["_generation_response"], True)
        self.assertIs(self._norm({"generation_response": False})["_generation_response"], False)
        self.assertNotIn("_generation_response", self._norm({}))


# --------------------------------------------------------------------- #
# 2. The response contract, built by the real server method
# --------------------------------------------------------------------- #
def exec_result(generated, cached, stop_reason="max_new_tokens", eos_pos=None,
                stop_on_eos=False, eos_ids=(2,), requested=None):
    g = torch.tensor([generated])
    return {
        "generated_ids": g,
        "past_key_values": ((torch.zeros(1),),),      # must never be sent
        "logits": torch.zeros(1, 1, 8),
        "requested_new_tokens": requested if requested is not None else len(generated),
        "generated_token_count": len(generated),
        "stop_reason": stop_reason,
        "eos_position": eos_pos,
        "eos_index_convention": "index into generated_ids, 0-based",
        "stop_on_eos": stop_on_eos,
        "eos_token_ids": list(eos_ids),
        "pending_suffix": g[..., -1:],
        "cached_generated_tokens": cached,
    }


class GenerationContract(unittest.TestCase):
    def test_absent_unless_requested(self):
        self.assertIsNone(srv()._build_generation_contract(exec_result([1, 2, 3], 2), None))
        self.assertIsNone(srv()._build_generation_contract(exec_result([1, 2, 3], 2), False))

    def test_carries_ids_counts_stop_reason_and_boundary(self):
        c = srv()._build_generation_contract(
            exec_result([11, 12, 13], cached=2, requested=5), True)
        self.assertEqual(c["generated_ids"], [11, 12, 13])
        self.assertEqual(c["generated_token_count"], 3)
        self.assertEqual(c["requested_new_tokens"], 5)
        self.assertEqual(c["stop_reason"], "max_new_tokens")
        self.assertEqual(c["pending_suffix"], [13])
        self.assertEqual(c["cached_generated_tokens"], 2)
        self.assertEqual(c["eos_index_convention"], "index into generated_ids, 0-based")

    def test_never_carries_kv(self):
        c = srv()._build_generation_contract(exec_result([1, 2], 1), True)
        blob = repr(c)
        for k in ("past_key_values", "pkv", "past_key_value"):
            self.assertNotIn(k, c)
        self.assertNotIn("past_key_values", blob)

    def test_ids_are_plain_ints_not_tensors(self):
        """Token IDs must survive serialisation exactly; history is never
        decoded to text and retokenised."""
        c = srv()._build_generation_contract(exec_result([5, 6], 1), True)
        self.assertTrue(all(isinstance(i, int) for i in c["generated_ids"]))
        self.assertTrue(all(isinstance(i, int) for i in c["pending_suffix"]))

    def test_eos_metadata_is_propagated(self):
        c = srv()._build_generation_contract(
            exec_result([7, 2], cached=1, stop_reason="eos", eos_pos=1,
                        stop_on_eos=True, eos_ids=(2, 32000)), True)
        self.assertEqual(c["stop_reason"], "eos")
        self.assertEqual(c["eos_position"], 1)
        self.assertIs(c["stop_on_eos"], True)
        self.assertEqual(c["eos_token_ids"], [2, 32000])

    def test_forward_only_result_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "forward-only"):
            srv()._build_generation_contract({"logits": torch.zeros(1, 1, 8)}, True)


class SanitizerUnchangedForForwardOnly(unittest.TestCase):
    """The existing preference must not move; that is why the contract is opt-in."""

    def test_forward_only_still_returns_logits_tensor(self):
        lg = torch.zeros(1, 3, 8)
        out = srv()._sanitize_result_payload({"logits": lg})
        self.assertIs(out, lg)

    def test_generation_result_still_returns_logits_by_default(self):
        r = exec_result([1, 2, 3], 2)
        out = srv()._sanitize_result_payload(r)
        self.assertIs(out, r["logits"],
                      "changing this would alter every existing generation caller")

    def test_sanitizer_never_returns_kv(self):
        r = exec_result([1, 2, 3], 2)
        self.assertNotIsInstance(srv()._sanitize_result_payload(r), tuple)


# --------------------------------------------------------------------- #
# 3. EOS accounting -- the real helper, from a finished sequence
# --------------------------------------------------------------------- #
class EosPositionFromSequence(unittest.TestCase):
    def test_finds_first_eos(self):
        self.assertEqual(
            eos_position_from_sequence(torch.tensor([[5, 5, 2, 7, 2]]), [2]), 2)

    def test_multiple_configured_ids(self):
        self.assertEqual(
            eos_position_from_sequence(torch.tensor([[5, 9, 3]]), [3, 9]), 1)

    def test_no_eos_reached(self):
        self.assertIsNone(eos_position_from_sequence(torch.tensor([[5, 6]]), [2]))

    def test_missing_eos_configuration(self):
        self.assertIsNone(eos_position_from_sequence(torch.tensor([[2, 2]]), []))

    def test_empty_sequence(self):
        self.assertIsNone(eos_position_from_sequence(torch.tensor([]), [2]))

    def test_index_is_into_generated_not_transcript(self):
        """Documented convention, pinned so it cannot drift silently."""
        self.assertEqual(eos_position_from_sequence(torch.tensor([[2]]), [2]), 0)


class ResolveEosIds(unittest.TestCase):
    @staticmethod
    def _m(gen=None, cfg=None):
        return types.SimpleNamespace(
            generation_config=types.SimpleNamespace(eos_token_id=gen),
            config=types.SimpleNamespace(eos_token_id=cfg))

    def test_request_wins_then_generation_config_then_config(self):
        self.assertEqual(_resolve_eos_ids(self._m(2, 3), {"eos_token_id": 9}), [9])
        self.assertEqual(_resolve_eos_ids(self._m(2, 3), {}), [2])
        self.assertEqual(_resolve_eos_ids(self._m(None, 3), {}), [3])

    def test_multi_eos_models_are_not_truncated(self):
        self.assertEqual(_resolve_eos_ids(self._m([128001, 128009]), {}), [128001, 128009])

    def test_absent_is_empty_not_a_guess(self):
        self.assertEqual(_resolve_eos_ids(self._m(), {}), [])


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------- #
# 4. The client-side allowlist and the wire round trip
# --------------------------------------------------------------------- #
class ClientSerializerAllowlist(unittest.TestCase):
    """A generation option must be listed on BOTH sides or it is dropped.

    The server normalizer was fixed first, where these keys could never arrive
    because the client serializer's allowlist discarded them. The same hazard is
    documented in that file for activation_directives, which once reached the
    worker empty and ran a silently unpatched forward.
    """

    def _extras(self, metadata):
        import torch as _t
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as S
        blob = S.serialize_execute_request(
            fingerprint="fp", inputs={"input_ids": _t.tensor([[1]])},
            extra_metadata=metadata)
        return S.deserialize_execute_request(blob)[3]

    def test_eos_options_survive_client_serialization(self):
        e = self._extras({"use_generate": True, "max_new_tokens": 4,
                          "stop_on_eos": True, "eos_token_id": [2, 32000],
                          "generation_response": True})
        self.assertIs(e["stop_on_eos"], True)
        self.assertEqual(e["eos_token_id"], [2, 32000])
        self.assertIs(e["generation_response"], True)

    def test_client_then_server_normalization_end_to_end(self):
        """The two allowlists composed, which is what actually runs."""
        e = self._extras({"use_generate": True, "max_new_tokens": 6,
                          "stop_on_eos": True, "generation_response": True})
        request = {"use_generate": True}
        srv()._normalize_qos_metadata(request, e)
        self.assertIs(request["_generation_params"]["stop_on_eos"], True)
        self.assertEqual(request["_generation_params"]["max_new_tokens"], 6)
        self.assertIs(request["_generation_response"], True)


class GenerationContractSurvivesTheWire(unittest.TestCase):
    def test_contract_is_json_serializable_inside_metrics(self):
        """It rides in `metrics`, the only free-form JSON the response carries."""
        import json
        c = srv()._build_generation_contract(
            exec_result([9, 2], cached=1, stop_reason="eos", eos_pos=1,
                        stop_on_eos=True), True)
        restored = json.loads(json.dumps({"metrics": {"generation": c}}))
        got = restored["metrics"]["generation"]
        self.assertEqual(got["generated_ids"], [9, 2])
        self.assertEqual(got["pending_suffix"], [2])
        self.assertEqual(got["stop_reason"], "eos")
        self.assertEqual(got["cached_generated_tokens"], 1)

    def test_round_trip_through_the_response_serializer(self):
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as S
        c = srv()._build_generation_contract(exec_result([4, 5, 6], cached=2), True)
        blob = S.serialize_execute_response(
            result=torch.zeros(1, 1, 4), metrics={"generation": c}, status="success")
        _result, metrics, status = S.deserialize_execute_response(blob)[:3]
        self.assertEqual(status, "success")
        self.assertEqual(metrics["generation"]["generated_ids"], [4, 5, 6])
        self.assertEqual(metrics["generation"]["pending_suffix"], [6])


class SingleSequenceOnly(unittest.TestCase):
    """batch > 1 is rejected rather than silently given ambiguous meaning."""

    def test_batch_greater_than_one_is_refused(self):
        r = exec_result([1, 2, 3], 2)
        r["generated_ids"] = torch.tensor([[1, 2, 3], [4, 5, 6]])
        with self.assertRaisesRegex(ValueError, "batch size 1 only"):
            srv()._build_generation_contract(r, True)

    def test_batch_one_is_accepted(self):
        c = srv()._build_generation_contract(exec_result([1, 2, 3], 2), True)
        self.assertEqual(c["generated_ids"], [1, 2, 3])


class LoopEstablishesNoGrad(unittest.TestCase):
    """Calling the loop without no_grad silently built autograd graphs.

    Production wraps it, but it is a module-level function now and a direct
    caller got no protection. Measured cost of the omission on TinyLlama at
    G=128: 19.49 ms/token against 14.40, +35% plus activation memory. This
    author's own first benchmark made exactly that mistake and misattributed the
    result to the loop being slower than transformers.generate().
    """

    def test_outputs_do_not_require_grad_even_when_caller_forgets(self):
        from djinn.server.hybrid_executor import run_generation_loop

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(4, 8))
                self.generation_config = types.SimpleNamespace(eos_token_id=None)
                self.config = types.SimpleNamespace(eos_token_id=None)

            def forward(self, input_ids=None, past_key_values=None, **kw):
                # A real parameter is used, so grad would be tracked if enabled.
                logits = (self.w.sum() * 0 + 1.0).expand(1, 1, 8).clone()
                return types.SimpleNamespace(
                    logits=logits, past_key_values=((torch.zeros(1, 1, 1, 1),),))

            def generate(self, *a, **k):
                raise AssertionError("must use the forward loop")

        self.assertTrue(torch.is_grad_enabled(), "test must run with grad on")
        out = run_generation_loop(Tiny(), {"input_ids": torch.tensor([[1]])},
                                  {"max_new_tokens": 3})
        self.assertFalse(out["generated_ids"].requires_grad)
        self.assertFalse(out["logits"].requires_grad,
                         "the loop must establish no_grad itself")
        self.assertIsNone(out["logits"].grad_fn)
