"""Independent native versus real region/store composition, CPU or tiny GPU.

Native module visits supply the execution-order oracle. Copy observations wrap
the real prefetch submission and its completion event, not the descriptor.
"""
import argparse
import copy
from contextlib import ExitStack
import json
from pathlib import Path
import torch

from fixtures import tiny_model
from reference import full_reference
from evidence import snapshot, seal, write_json
from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.continuation_contract import SCHEMA
from djinn.server.persistent_state_store import PersistentStateStore


def exercise(kind, slots, device='cpu', seed=7, prefetch=True, *,
             model=None, resident_blocks=0, residency_policy='registration', cuts=(0, 2, 1)):
    model = (tiny_model(kind, seed) if model is None else model).to(device)
    native = copy.deepcopy(model)
    sd = model.state_dict()
    # Inspect alignment without allocating a large window. The real ring then
    # reserves exactly N aligned maximum-block slots: all blocks must stream.
    probe = WeightRingBuffer(1, device='cpu', streaming_slots=slots, slot_sizing='exact')
    blocks = probe._partition_into_blocks(sd, list(sd))
    maximum = max(probe._align_up(b.total_bytes) for b in blocks)
    capacity = maximum * (slots + resident_blocks)
    assert capacity < sum(t.numel() * t.element_size() for t in sd.values())
    ring = WeightRingBuffer(capacity, device=device, streaming_slots=slots, slot_sizing='exact',
                           residency_policy=residency_policy)
    reg = ring.register_model('pinned-tiny', sd)
    streamer = WeightStreamer(ring, device=torch.device(device))
    hooks = RingBufferHookManager(model, ring, 'pinned-tiny', streamer=streamer)
    hooks.install_hooks()
    if not prefetch:
        hooks._prefetch_region_future = lambda **kwargs: None
    model._djinn_ring_streaming = hooks
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            module._buffers[name] = buffer.to(device)
    store = PersistentStateStore(device=device, host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    ids = torch.tensor([[1, 4, 9, 2, 8, 3, 10]], device=device)
    donor_ids = ids.clone(); donor_ids[0, 3] = 6
    extra = {'attention_mask': torch.ones_like(ids)}
    if kind != 'opt': extra['position_ids'] = torch.arange(7, device=device).unsqueeze(0) + 3
    by_name = {b.block_name: b for b in reg.blocks}
    native_modules = dict(native.named_modules())
    runtime_modules = dict(model.named_modules())
    copies = []
    original_prefetch = streamer.prefetch_block
    def copying(model_id, index):
        before = streamer.stats['total_bytes_prefetched']
        original_prefetch(model_id, index)
        delta = streamer.stats['total_bytes_prefetched'] - before
        if delta:
            slot = reg.streaming_slots[reg.block_to_slot[index]]
            copies.append((index, delta, slot.ready_event))
    streamer.prefetch_block = copying
    rows, payload = [], {}

    def observed(fn, modules):
        visits = []
        with ExitStack() as scope:
            for name in by_name:
                scope.callback(modules[name].register_forward_pre_hook(lambda _m, _a, n=name: visits.append(n)).remove)
            result = fn()
        if device != 'cpu': torch.cuda.synchronize()
        return result, visits
    def call(inputs=None, owner='A', **request):
        return executor.execute(model, inputs or {}, owner=owner, fingerprint='pinned-tiny', request={'schema': SCHEMA, **request})
    try:
        for cut in cuts:
            _, donor_hidden = full_reference(native, donor_ids, cut, inputs=extra)
            _, donor = call({'input_ids': donor_ids, **extra}, op='capture', cut=cut, role='donor')
            (initial, recipient), initial_visits = observed(lambda: call({'input_ids': ids, **extra}, op='capture', cut=cut, role='recipient'), runtime_modules)
            original = {k: e.device_tensor.detach().to('cpu', copy=True) for k, e in store._entries.items()}
            store.park_session('A')
            call({'input_ids': donor_ids, **extra}, op='forward', owner='B')
            for update in ['identity', 'donor_all_channels', 'donor_first_half_channels']:
                expected, native_visits = observed(lambda: full_reference(native, ids, cut, inputs=extra,
                    donor=donor_hidden[:, -1:, :], update=update), native_modules)
                expected = expected[0]
                # Independent full-native visits locate the cut's descendants;
                # skip all visits through the LAST module belonging to that cut.
                prefix = ('transformer.h.' if kind == 'gpt2' else 'model.layers.' if kind == 'llama' else 'model.decoder.layers.') + str(cut)
                last = max(i for i, name in enumerate(native_visits) if name == prefix or name.startswith(prefix + '.'))
                suffix_visits = native_visits[last + 1:]
                copies.clear()
                (actual, metadata), visits = observed(lambda: call(op='resume', handle=recipient['handle'], update=update,
                    **({'donor': donor['handle']} if update != 'identity' else {})), runtime_modules)
                actual = actual['logits']
                expected_copies = [(by_name[name].block_idx, by_name[name].total_bytes) for name in suffix_visits if not by_name[name].is_resident]
                observed_copies = [(i, n) for i, n, _ in copies]
                tolerance = {'atol': 1e-6, 'rtol': 1e-5} if device == 'cpu' else {'atol': 0, 'rtol': 0}
                checks = dict(output=actual.shape == expected.shape and bool(torch.isfinite(actual).all()) and torch.allclose(actual, expected, **tolerance),
                    visits=visits == suffix_visits, copies=observed_copies == expected_copies,
                    completed=all(event is None or event.query() for _, _, event in copies),
                    immutable=all(torch.equal((e.device_tensor if e.device_tensor is not None else e.host_tensor).cpu(), original[k])
                                  for k, e in store._entries.items()),
                    declared=metadata['execution_region']['modules'] == visits,
                    provenance=all(f['origin'] in {'declared', 'derived'} for f in metadata['lifecycle']))
                if not prefetch:
                    checks['demand_loads_charged'] = metadata['execution_region']['demand_loads'] == len(expected_copies)
                key = f'{cut}-{update}'
                payload[key] = {'actual': actual.cpu(), 'expected': expected.cpu()}
                rows.append(dict(kind=kind, slots=slots, cut=cut, update=update, checks=checks,
                    native_full_visits=native_visits, actual_visits=visits, copies=observed_copies, expected_copies=expected_copies))
            store.release_session('A'); executor.release_session_metadata('A')
        assert not store._entries and not executor._records
    finally:
        if device != 'cpu': torch.cuda.synchronize()
        hooks.remove_hooks()
    return rows, payload


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--device', choices=['cpu', 'cuda'], required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); out = snapshot(a.out)
    torch.set_num_threads(1)
    result = {'device': a.device, 'rows': [], 'complete': False}
    try:
        for kind in ['gpt2', 'llama', 'opt']:
            for slots in [1, 2, 3]:
                rows, payload = exercise(kind, slots, a.device)
                torch.save(payload, out / f'{kind}_{slots}.pt')
                result['rows'].extend(rows)
                print(kind, slots, all(all(r['checks'].values()) for r in rows), flush=True)
        result['complete'] = True
    finally:
        result['qualified'] = result['complete'] and len(result['rows']) == 81 and all(all(r['checks'].values()) for r in result['rows'])
        write_json(out / 'result.json', result); seal(out)
    return 0 if result['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
