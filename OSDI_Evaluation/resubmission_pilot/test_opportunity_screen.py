import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from native_quality import DATA
from opportunity_screen import CONFIG, REFERENCE, common_prefix, geometry, kv_bytes_per_token, validate_reference
from incumbent_residency_probe import assess_rows
from reduce_opportunity import reduce

CAPTURE=REFERENCE.parents[2]/'20260906_r8_opportunity'


class ScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=json.loads(REFERENCE.read_text());cls.data=json.loads(DATA.read_text())
        cls.config=json.loads(CONFIG.read_text())

    def test_complete_reference(self):
        self.assertEqual(len(validate_reference(self.reference,self.data)),42)

    def test_missing_duplicate_reordered_or_altered_turn_refused(self):
        for mutation in ('missing','duplicate','reordered','gold','ids','precision'):
            ref=copy.deepcopy(self.reference)
            if mutation=='missing':ref['rows'].pop()
            if mutation=='duplicate':ref['rows'][1]=ref['rows'][0]
            if mutation=='reordered':ref['rows'].reverse()
            if mutation=='gold':ref['rows'][0]['gold']=987654321
            if mutation=='ids':ref['rows'][0]['prompt_ids'][0]=True
            if mutation=='precision':ref['environment']['dtype']='torch.float16'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                validate_reference(ref,self.data)

    def test_gqa_geometry_and_element_size(self):
        self.assertEqual(kv_bytes_per_token(self.config),57344)
        self.assertEqual(kv_bytes_per_token(self.config,4),114688)
        c=dict(self.config,num_key_value_heads=28)
        self.assertEqual(kv_bytes_per_token(c),57344*7)
        with self.assertRaises(ValueError):kv_bytes_per_token(dict(c,use_sliding_window=True))

    def test_prefix_boundary_cases(self):
        self.assertEqual(common_prefix([1,2],[1,2,3]),2)
        self.assertEqual(common_prefix([1,2],[1,3]),1)
        self.assertEqual(common_prefix([],[1]),0)

    def test_pending_token_not_counted_as_cached(self):
        row=dict(id='x',turn=0,prompt_ids=[1,2],generated_ids=[3,4])
        result=geometry([row],self.config)
        self.assertEqual(result['records'][0]['potential_cached_tokens'],3)

    def test_reformatted_history_not_called_append_compatible(self):
        rows=[dict(id='x',turn=0,prompt_ids=[1,2],generated_ids=[3,4]),
              dict(id='x',turn=1,prompt_ids=[1,2,9,4],generated_ids=[5])]
        result=geometry(rows,self.config)
        self.assertEqual(result['append_compatible'],0)
        self.assertIsNone(result['transitions'][0]['chunk_controls']['16']['djinn_full_h2d_bytes'])

    def test_all_calibration_not_just_successes(self):
        g=geometry(self.reference['rows'],self.config)
        self.assertEqual((len(g['records']),g['interturns'],g['append_compatible']),(42,30,28))
        self.assertFalse(g['performance_comparison'])

    def test_gpu_reducer_discriminates(self):
        refs=[dict(id='x',turn=0,prompt_ids=list(range(19)),generated_ids=[20,21]),
              dict(id='x',turn=1,prompt_ids=list(range(19))+[20,21,22],generated_ids=[23])]
        rows=[dict(r,num_cached_tokens=0 if i==0 else 16,
                   gpu_reset_attempts=[] if i==0 else [dict(success=True)],
                   metrics_before=[dict(name='vllm:external_prefix_cache_hits',value=0)],
                   metrics_after=[dict(name='vllm:external_prefix_cache_hits',value=0 if i==0 else 16)]) for i,r in enumerate(refs)]
        self.assertEqual(assess_rows(rows,refs,16)['reference_output_matches'],2)
        for mutation in ('missing','empty_output','wrong_output','wrong_hit','no_reset','wrong_prompt','counter'):
            bad=copy.deepcopy(rows)
            if mutation=='missing':bad.pop()
            if mutation=='empty_output':bad[1]['generated_ids']=[]
            if mutation=='wrong_output':bad[1]['generated_ids']=[999]
            if mutation=='wrong_hit':bad[1]['num_cached_tokens']=0
            if mutation=='no_reset':bad[1]['gpu_reset_attempts']=[]
            if mutation=='wrong_prompt':bad[1]['prompt_ids']=[1]
            if mutation=='counter':bad[1]['metrics_after'][0]['value']=0
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):assess_rows(bad,refs,16)

    def test_saved_reduction_keeps_both_oracles_separate(self):
        result=reduce(CAPTURE)
        for arm in result['arms'].values():
            self.assertEqual(arm['native_gate'],'FAIL')
            self.assertEqual(arm['native_matches'],[True,True,True,True,False])
            self.assertEqual(arm['same_engine_restore_control']['reference_output_matches'],5)
        self.assertEqual(result['arms']['256']['old_prefix_tail_tokens'],[179,226,29,89])
        self.assertEqual(result['arms']['16']['old_prefix_tail_tokens'],[3,2,13,9])

    def test_saved_reducer_mutations(self):
        paths=['cold_control_attempt1/result.json']
        for chunk in (256,16):
            paths.extend([f'chunk{chunk}_attempt1/result.json',f'chunk{chunk}_attempt1/lmcache_server.log'])
        for mutation in ('empty_output','missing_turn','wrong_counter','wrong_cold_input','missing_log','config'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory(prefix='djinn-r8-reducer-') as tmp:
                root=Path(tmp)
                for relative in paths:
                    dst=root/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(CAPTURE/relative,dst)
                path=root/'chunk16_attempt1/result.json';obj=json.loads(path.read_text())
                if mutation=='empty_output':obj['rows'][1]['generated_ids']=[]
                if mutation=='missing_turn':obj['rows'].pop()
                if mutation=='config':obj['engine_config']['dtype']='float16'
                if mutation=='wrong_counter':
                    for metric in obj['rows'][1]['metrics_after']:
                        if metric['name']=='vllm:external_prefix_cache_hits':metric['value']=0
                path.write_text(json.dumps(obj))
                if mutation=='wrong_cold_input':
                    path=root/'cold_control_attempt1/result.json';obj=json.loads(path.read_text())
                    obj['rows'][0]['prompt_ids']=[1];path.write_text(json.dumps(obj))
                if mutation=='missing_log':(root/'chunk16_attempt1/lmcache_server.log').write_text('')
                with self.assertRaises(ValueError):reduce(root)


if __name__=='__main__':unittest.main()
