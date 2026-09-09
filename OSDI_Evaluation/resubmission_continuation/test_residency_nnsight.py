"""CPU explicit-map checks in the pinned NNsight environment."""
import unittest
from transformers import OPTConfig,GPT2Config
from residency_nnsight_backend import opt_device_map


class MapTests(unittest.TestCase):
    def test_map_residency_and_full_module_coverage(self):
        for count in (0,1,30,33,48):
            for policy in ('prefix_layers','tail_layers'):
                with self.subTest(count=count,policy=policy):
                    config=OPTConfig(num_hidden_layers=48,hidden_size=7168,word_embed_proj_dim=7168)
                    mapping=opt_device_map(config,count,policy)
                    actual=[i for i in range(48) if mapping[f'model.decoder.layers.{i}']==0]
                    expected=list(range(count) if policy=='prefix_layers' else range(48-count,48))
                    self.assertEqual(actual,expected)
                    self.assertEqual(len(mapping),52)
                    self.assertTrue(all(v==0 for k,v in mapping.items() if '.layers.' not in k))
        projected=opt_device_map(OPTConfig(hidden_size=64,word_embed_proj_dim=32,num_hidden_layers=3),1,'tail_layers')
        self.assertEqual(projected['model.decoder.project_in'],0)
        self.assertEqual(projected['model.decoder.project_out'],0)

    def test_refusals(self):
        for count in (True,-1,49,1.5,'30'):
            with self.assertRaises(ValueError):opt_device_map(OPTConfig(num_hidden_layers=48),count,'tail_layers')
        with self.assertRaises(ValueError):opt_device_map(GPT2Config(),1,'tail_layers')
        with self.assertRaises(ValueError):opt_device_map(OPTConfig(),1,'unknown')


if __name__=='__main__':unittest.main(verbosity=2)
