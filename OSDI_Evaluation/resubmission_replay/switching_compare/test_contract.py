import json
from pathlib import Path
import tempfile
import unittest

from OSDI_Evaluation.resubmission_replay.switching_compare import contract
from OSDI_Evaluation.resubmission_replay.switching_policy import policy


class ContractTests(unittest.TestCase):
    def test_three_real_pinned_geometry_has_hits_and_pressure_for_both_arms(self):
        for arm, placement in (("djinn", "contiguous"), ("baseline", "packed")):
            with self.subTest(arm=arm):
                sizes = contract.footprints(arm)
                self.assertGreater(sum(sizes.values()), contract.GPU_WEIGHT_BUDGET)
                rows = policy.plan_lru(contract.TRACE, sizes, contract.GPU_WEIGHT_BUDGET, placement)
                audited = policy.audit_lru_history(contract.TRACE, sizes, contract.GPU_WEIGHT_BUDGET, rows, placement)
                self.assertGreater(audited["hits"], 0)
                self.assertGreater(audited["evictions"], 0)
                self.assertTrue(any(len(row["resident_lru_order"]) > 1 for row in rows))

    def test_baseline_is_not_charged_ring_alias_duplication(self):
        self.assertTrue(all(contract.footprints("baseline")[k] < contract.footprints("djinn")[k]
                            for k in contract.MODELS))
        self.assertGreater(contract.footprints("djinn")["A"] + contract.footprints("djinn")["B"],
                           contract.GPU_WEIGHT_BUDGET)
        self.assertLess(contract.footprints("baseline")["A"] + contract.footprints("baseline")["B"],
                        contract.GPU_WEIGHT_BUDGET)

    def test_returned_protocol_is_not_mutable_global_state(self):
        value = contract.protocol()
        value["models"]["A"]["input_ids"].clear()
        value["trace"].clear()
        self.assertEqual(len(contract.protocol()["models"]["A"]["input_ids"]), 23)
        self.assertEqual(len(contract.protocol()["trace"]), 12)

    def test_exact_complete_parameter_and_buffer_inventories(self):
        for key, parameters, buffers in (("A", 149, 24), ("B", 293, 48), ("C", 77, 12)):
            self.assertEqual(len(contract.expected_parameter_names(key)), parameters)
            inventory = contract.expected_buffer_inventory(key)
            self.assertEqual(len(inventory), buffers)
            self.assertEqual(sum(value["bytes"] for value in inventory.values()), contract.MODELS[key]["expected_aux_bytes"])

    def test_stopping_precision_budget_or_checkpoint_changes_refuse(self):
        with tempfile.TemporaryDirectory(prefix="r9ab_contract_") as directory:
            path = Path(directory) / "protocol.json"
            path.write_text(json.dumps(contract.protocol()))
            self.assertEqual(contract.load_protocol(path), contract.protocol())
            for field, bad in (("stop_on_eos", True), ("absolute_tolerance", 1e-3),
                               ("gpu_weight_budget_bytes", 2 ** 31), ("generated_tokens", 1)):
                value = contract.protocol()
                value[field] = bad
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    contract.load_protocol(path)
            value = contract.protocol()
            value["models"]["A"]["revision"] = "main"
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                contract.load_protocol(path)

    def test_unknown_arm_refuses(self):
        with self.assertRaises(ValueError):
            contract.footprints("no_cache")


if __name__ == "__main__":
    unittest.main()
