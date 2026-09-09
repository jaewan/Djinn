import copy
import unittest
from reduce import c3_structure, compare_vectors, incumbent_structure, quality_summary


def valid_wire():
    captured=dict(entries=3,physical_device_bytes=4608,physical_host_bytes=0)
    parked=dict(entries=3,parked_bytes=4608,physical_device_bytes=0,physical_host_bytes=4608)
    closed=dict(entries=0,physical_device_bytes=0,physical_host_bytes=0)
    return dict(completed=True,client_cuda_devices=0,arm='djinn',rows=[dict(id=0,
        close={'status':'success'},worker_captured=captured,worker_parked=parked,worker_closed=closed,
        stale_patch_refused=True,stale_patch_error='session r7-djinn-0 lease expired',
        cost_ms={k:1. for k in ['capture','park','colleague','patch_3','patch_6','patch_9','close']})])


class ReductionTests(unittest.TestCase):
    def test_wire_positive(self):c3_structure(valid_wire(),[0])
    def test_missing_case(self):
        r=valid_wire();r['rows']=[]
        with self.assertRaises(ValueError):c3_structure(r,[0])
    def test_noop_park(self):
        r=valid_wire();r['rows'][0]['worker_parked']['physical_device_bytes']=4608
        with self.assertRaises(ValueError):c3_structure(r,[0])
    def test_fake_host(self):
        r=valid_wire();r['rows'][0]['worker_parked']['physical_host_bytes']=0
        with self.assertRaises(ValueError):c3_structure(r,[0])
    def test_close_leak(self):
        r=valid_wire();r['rows'][0]['worker_closed']['physical_device_bytes']=1536
        with self.assertRaises(ValueError):c3_structure(r,[0])
    def test_network_error_is_not_state_refusal(self):
        r=valid_wire();r['rows'][0]['stale_patch_error']='ConnectionResetError'
        with self.assertRaises(ValueError):c3_structure(r,[0])
    def test_close_error(self):
        r=valid_wire();r['rows'][0]['close']['status']='error'
        with self.assertRaises(ValueError):c3_structure(r,[0])
    def test_endpoint_missing(self):
        r=valid_wire();del r['rows'][0]['cost_ms']['close']
        with self.assertRaises(ValueError):c3_structure(r,[0])
    def test_timing_intervals(self):
        r=valid_wire();row=r['rows'][0];row['row_start_monotonic_ns']=0
        row['cost_intervals_ns']={k:[i*1000000,(i+1)*1000000] for i,k in enumerate(row['cost_ms'])}
        c3_structure(r,[0],require_intervals=True)
        row['cost_ms']['close']=.001
        with self.assertRaises(ValueError):c3_structure(r,[0],require_intervals=True)
    def test_quality_flags_not_authority(self):
        data=[dict(id='x',annotation=dict(dialogue_break=['q'],exe_ans_list=[2]))]
        row=dict(id='x',turn=0,question='q',gold=2,text='{"expression":"1+1"}',value=2.,correct=True)
        r=dict(completed=True,selected_ids=['x'],rows=[row],correct_turns=1,all_correct_conversations=1)
        self.assertEqual(quality_summary(r,data)['correct_turns'],1)
        for field,value in [('text','{"expression":"3"}'),('gold',3),('correct',False),('turn',1)]:
            bad=copy.deepcopy(r);bad['rows'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):quality_summary(bad,data)
    def test_output_and_oracle_mutations(self):
        import torch
        expected={l:{'clean':torch.tensor([1.,2.]),'corrupt':torch.tensor([2.,1.]),'patched':torch.tensor([1.5,2.])} for l in [3,6,9]}
        actual={'capture':expected[3]['clean'],'colleague':expected[3]['corrupt'],'post_close':expected[3]['corrupt']}
        actual.update({f'patch_{l}':expected[l]['patched'] for l in [3,6,9]})
        compare_vectors(actual,expected,torch)
        for name in actual:
            bad=copy.deepcopy(actual);bad[name][0]+=1
            with self.subTest(name=name),self.assertRaises(ValueError):compare_vectors(bad,expected,torch)
        bad=copy.deepcopy(actual);del bad['patch_9']
        with self.assertRaises(ValueError):compare_vectors(bad,expected,torch)
        bad=copy.deepcopy(expected);bad[3]['corrupt']=bad[3]['patched']
        with self.assertRaises(ValueError):compare_vectors(actual,bad,torch)
    def test_incumbent_modes_and_hits(self):
        native={'rows':[{'prompt_ids':[1,2],'generated_ids':[3,4]}]}
        phases=['cold_store','gpu_hit','external_restore','fresh_engine_external_restore']
        r=dict(completed=True,connector='mp',gpu_prefix_reset=True,prompt_ids=[1,2],rows=[dict(
            phase=p,generated_ids=[3,4],num_cached_tokens=1,
            metrics_before=[dict(name='vllm:external_prefix_cache_hits',value=0)],
            metrics_after=[dict(name='vllm:external_prefix_cache_hits',value=1)]) for p in phases])
        self.assertTrue(incumbent_structure(r,native)['qualified'])
        bad=copy.deepcopy(r);bad['rows'].pop()
        with self.assertRaises(ValueError):incumbent_structure(bad,native)
        bad=copy.deepcopy(r);bad['rows'][-1]['generated_ids']=[99]
        with self.assertRaises(ValueError):incumbent_structure(bad,native)
        bad=copy.deepcopy(r);bad['rows'][-1]['metrics_after'][0]['value']=0
        with self.assertRaises(ValueError):incumbent_structure(bad,native)
        bad=copy.deepcopy(r);bad['gpu_prefix_reset']=False
        with self.assertRaises(ValueError):incumbent_structure(bad,native)


if __name__=='__main__':unittest.main()
