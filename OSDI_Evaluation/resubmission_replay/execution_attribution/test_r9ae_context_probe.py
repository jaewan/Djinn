"""CPU discrimination for the new diagnostic; no CUDA initialization."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from OSDI_Evaluation.resubmission_replay.execution_attribution import context_probe as probe


def fixture():
    spec = probe.protocol()
    tensor = torch.arange(50257, dtype=torch.float32).reshape(1, 1, -1)
    report = {
        "schema": "r9ae-import-context/1", "completed": True, "failure": None,
        "source_boundary": {"unchanged": True, "checked": 8, "drift": []},
        "references": [{"ids": list(range(50)), "logits_file": "ref0"},
                       {"ids": list(range(50)), "logits_file": "ref1"}],
        "loaded_revision": spec["model"]["revision"],
        "cuda_initialized_before_loading": False, "djinn_imported_initially": False,
        "model_bindings_unchanged": True, "factory_bindings_restored": True,
        "cuda_peak_allocated_bytes": 400_000_000, "process_peak_bytes": 700_000_000,
        "visits": [],
    }
    for stage in spec["stages"]:
        for desired in stage["visits"]:
            f = desired["factories"]
            tick = len(report["visits"])*10
            report["visits"].append({"stage": stage["name"], **desired,
                "forward_count": 50, "grad_enabled": False,
                "inference_mode": desired["mode"] == "inference", "model_instance": 10,
                "stream": 20, "requires_grad_count": 148, "parameter_count": 148,
                "start_ns": tick+1, "submitted_ns": tick+2, "complete_ns": tick+3, "cpu_output_ns": tick+4,
                "ids": list(range(50)), "logits_file": "result",
                "factory_observation": None if f == "native" else {
                    "count": 41, "all_original": f == "restored_original",
                    "all_installed_wrappers": f == "wrapped"}})
    return spec, report, {"ref0": tensor, "ref1": tensor.clone(), "result": tensor.clone()}


class ReductionTests(unittest.TestCase):
    def test_positive(self):
        spec, report, tensors = fixture()
        verdict = probe.reduce_report(spec, report, tensors.__getitem__)
        self.assertTrue(verdict["accepted"], verdict)
        self.assertEqual(verdict["pass"], 26)

    def test_named_report_corruptions(self):
        mutations = {
            "complete_history": lambda r: r["visits"].pop(),
            "visit_17": lambda r: r["visits"][-1].update(ids=[]),
            "visit_16": lambda r: r["visits"][-2].update(forward_count=49),
            "visit_15": lambda r: r["visits"][-3].update(inference_mode=True),
            "visit_14": lambda r: r["visits"][-4]["factory_observation"].update(all_original=True),
            "identity": lambda r: r.update(model_bindings_unchanged=False),
            "resource_limits": lambda r: r.update(cuda_peak_allocated_bytes=None),
            "source": lambda r: r["source_boundary"].update(unchanged=False, drift=["file"]),
            "finished": lambda r: r.update(completed=False),
            "reference_repeat": lambda r: r["references"][-1].update(ids=[1]),
        }
        for failed, mutation in mutations.items():
            with self.subTest(failed=failed):
                spec, report, tensors = fixture()
                self.assertTrue(probe.reduce_report(spec, report, tensors.__getitem__)["accepted"])
                mutation(report)
                result = probe.reduce_report(spec, report, tensors.__getitem__)
                self.assertFalse(result["accepted"])
                self.assertFalse(result["checks"][failed])

    def test_full_tensor_mutations(self):
        for kind in ("last_value", "truncated", "nan", "dtype", "empty"):
            with self.subTest(kind=kind):
                spec, report, tensors = fixture()
                if kind == "last_value":
                    tensors["result"][0, 0, -1] += 1
                elif kind == "truncated":
                    tensors["result"] = tensors["result"][:, :, :-1]
                elif kind == "nan":
                    tensors["result"][0, 0, -1] = float("nan")
                elif kind == "dtype":
                    tensors["result"] = tensors["result"].double()
                else:
                    tensors["result"] = torch.empty(0)
                result = probe.reduce_report(spec, report, tensors.__getitem__)
                self.assertFalse(result["checks"]["visit_17"])

    def test_spec_mutation(self):
        spec, report, tensors = fixture()
        spec["absolute_tolerance"] = 1
        self.assertFalse(probe.reduce_report(spec, report, tensors.__getitem__)["checks"]["scope"])

    def test_overlapping_history_and_bool_tokens_refuse(self):
        for mutation in ("overlap", "bool_token", "factory_count"):
            with self.subTest(mutation=mutation):
                spec, report, tensors = fixture()
                self.assertTrue(probe.reduce_report(spec, report, tensors.__getitem__)["accepted"])
                if mutation == "overlap":
                    for row in report["visits"]:
                        row.update(start_ns=1, submitted_ns=2, complete_ns=3, cpu_output_ns=4)
                elif mutation == "bool_token":
                    report["visits"][-1]["ids"][1] = True
                else:
                    report["visits"][-1]["factory_observation"]["count"] = 1
                result = probe.reduce_report(spec, report, tensors.__getitem__)
                self.assertFalse(result["checks"]["serialized_history_and_token_types"])


class FactoryTests(unittest.TestCase):
    def test_restores_on_success_and_failure(self):
        original, wrapped = lambda: 1, lambda: 2
        module = SimpleNamespace(empty=wrapped)
        interceptor = SimpleNamespace(_original_functions={"empty": original})
        for throws in (False, True):
            with self.subTest(throws=throws):
                try:
                    with probe.original_factories(module, interceptor, True) as observed:
                        self.assertIs(module.empty, original)
                        self.assertTrue(observed["all_original"])
                        self.assertFalse(observed["all_installed_wrappers"])
                        if throws:
                            raise ValueError("intentional")
                except ValueError:
                    self.assertTrue(throws)
                self.assertIs(module.empty, wrapped)

    def test_wrapped_control_is_not_treated_as_unwrapped(self):
        original, wrapped = lambda: 1, lambda: 2
        module = SimpleNamespace(empty=wrapped)
        with probe.original_factories(module, SimpleNamespace(_original_functions={"empty": original}), False) as observed:
            self.assertIs(module.empty, wrapped)
            self.assertFalse(observed["all_original"])
            self.assertTrue(observed["all_installed_wrappers"])

    def test_missing_wrapper_refuses(self):
        fn = lambda: 1
        with self.assertRaisesRegex(RuntimeError, "expected installed"):
            with probe.original_factories(SimpleNamespace(empty=fn), SimpleNamespace(_original_functions={"empty": fn}), True):
                self.fail("unreachable")


if __name__ == "__main__":
    unittest.main()
