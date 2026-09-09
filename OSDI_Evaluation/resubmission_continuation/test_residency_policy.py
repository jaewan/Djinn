"""Actual allocator/hook/continuation checks; no checkpoints or GPU required."""
import copy
import pytest
import torch
from fixtures import tiny_model
from regions import exercise
from djinn.backend.runtime.ring_buffer import WeightRingBuffer


def state():
    # Separate 16-byte aligned tensors; one homogeneous numbered family.
    return {'embed.weight': torch.arange(16, dtype=torch.float32),
        **{f'layers.{i}.weight': torch.arange(64, dtype=torch.float32).reshape(8,8)+i for i in range(9)},
        'head.weight': torch.arange(16, dtype=torch.float32)}


def register(policy, slots=2):
    ring=WeightRingBuffer(1280,'cpu',streaming_slots=slots,slot_sizing='exact',residency_policy=policy)
    return ring,ring.register_model('m',state())


def test_default_and_environment(monkeypatch):
    monkeypatch.delenv('DJINN_RING_RESIDENCY_POLICY',raising=False)
    assert WeightRingBuffer(1,'cpu').residency_policy=='registration'
    monkeypatch.setenv('DJINN_RING_RESIDENCY_POLICY','tail_layers')
    assert WeightRingBuffer(1,'cpu').residency_policy=='tail_layers'
    assert WeightRingBuffer(1,'cpu',residency_policy='registration').residency_policy=='registration'
    with pytest.raises(ValueError,match='residency_policy'):
        WeightRingBuffer(1,'cpu',residency_policy='unknown')


@pytest.mark.parametrize('slots',[1,2,3])
def test_exact_resident_exchange_and_unchanged_layout(slots):
    old,oreg=register('registration',slots);new,nreg=register('tail_layers',slots)
    assert [b.block_name for b in oreg.blocks]==[b.block_name for b in nreg.blocks]
    oldlayers=[b.block_name for b in oreg.blocks if b.is_resident and b.block_name.startswith('layers.')]
    newlayers=[b.block_name for b in nreg.blocks if b.is_resident and b.block_name.startswith('layers.')]
    assert oldlayers==[f'layers.{i}' for i in range(len(oldlayers))]
    assert newlayers==[f'layers.{i}' for i in range(9-len(oldlayers),9)] and newlayers!=oldlayers
    assert oreg.resident_bytes==nreg.resident_bytes
    assert oreg.streamed_bytes==nreg.streamed_bytes
    assert [(b.block_name,b.is_resident) for b in oreg.blocks if not b.block_name.startswith('layers.')]==[(b.block_name,b.is_resident) for b in nreg.blocks if not b.block_name.startswith('layers.')]
    for key in ('resident_footprint_bytes','staging_bytes','unused_bytes'):
        assert oreg.streaming_layout[key]==nreg.streaming_layout[key]
    assert nreg.streaming_layout['residency_policy']=='tail_layers'
    ranges=sorted([(a.offset,a.end_offset()) for a in nreg.layer_allocations.values() if a.is_resident]+[(s.offset,s.offset+s.capacity_bytes) for s in nreg.streaming_slots])
    assert all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:])) and ranges[-1][1]<=new.capacity_bytes


@pytest.mark.parametrize('bad',['heterogeneous','missing_family','multiple_families'])
def test_unsupported_refused_before_copy(bad):
    sd=state()
    if bad=='heterogeneous':sd['layers.2.weight']=torch.ones(4,4)
    elif bad=='missing_family':sd={k.replace('layers.','blocks.'):v for k,v in sd.items()}
    else:sd['other.layers.0.weight']=torch.ones(8,8)
    ring=WeightRingBuffer(1280,'cpu',streaming_slots=2,slot_sizing='exact',residency_policy='tail_layers')
    before=ring.buffer.clone()
    with pytest.raises(ValueError,match='equal-footprint'):
        ring.register_model('m',sd)
    assert not ring.registrations and torch.equal(before,ring.buffer)


@pytest.mark.parametrize('slots',[1,2,3])
@pytest.mark.parametrize('policy',['registration','tail_layers'])
def test_actual_regions_repeated_cuts_and_aliases(slots,policy):
    model=tiny_model('opt',7)
    model.model.decoder.layers=torch.nn.ModuleList([copy.deepcopy(model.model.decoder.layers[i%3]) for i in range(9)])
    model.config.num_hidden_layers=9
    model.eval()  # Newly assigned ModuleList itself starts in training mode.
    rows,_=exercise('opt',slots,model=model,resident_blocks=3,residency_policy=policy,cuts=(1,7,4))
    assert len(rows)==9 and all(all(r['checks'].values()) for r in rows)


def test_residency_expectation_discriminates_noop(monkeypatch):
    original=WeightRingBuffer._resident_block_indices
    def ignores_policy(self,*args):
        saved=self.residency_policy;self.residency_policy='registration'
        try:return original(self,*args)
        finally:self.residency_policy=saved
    monkeypatch.setattr(WeightRingBuffer,'_resident_block_indices',ignores_policy)
    with pytest.raises(AssertionError):test_exact_resident_exchange_and_unchanged_layout(2)
