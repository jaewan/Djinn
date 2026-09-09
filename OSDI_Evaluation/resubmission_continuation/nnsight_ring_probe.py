"""CPU-only composition probe: does NNsight skip bypass existing ring hooks?

No runtime change, timing claim or assertion of unique novelty. Preserve both
numerical agreement and actual prefetch byte counts; normal full-pass ring policy.
"""
import argparse
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import torch
from evidence import REPO, snapshot, seal, write_json
sys.path.insert(0, str(REPO))
from fixtures import tiny_model
from nnsight_backend import Service, UPDATES
from nnsight_qualification import native
from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ordered', action='store_true', help='declare the known full model schedule, still unaware of skips')
    a = ap.parse_args(); out = snapshot(a.out); torch.set_num_threads(1)
    rows = []
    for slots in (1, 2, 3):
        model = tiny_model('opt', 7); reference = copy.deepcopy(model)
        state = model.state_dict()
        probe = WeightRingBuffer(1, 'cpu', streaming_slots=slots, slot_sizing='exact')
        parts = probe._partition_into_blocks(state, list(state)); maximum = max(probe._align_up(b.total_bytes) for b in parts)
        ring = WeightRingBuffer(maximum * slots, 'cpu', streaming_slots=slots, slot_sizing='exact')
        reg = ring.register_model('probe', state); streamer = WeightStreamer(ring, device=torch.device('cpu'))
        hooks = RingBufferHookManager(model, ring, 'probe', streamer=streamer); hooks.install_hooks()
        try:
            service = Service(model)
            names = ['model.decoder.embed_tokens', 'model.decoder.embed_positions', 'model.decoder.project_in',
                *[f'model.decoder.layers.{i}' for i in range(3)], 'model.decoder.final_layer_norm', 'model.decoder.project_out', 'lm_head']
            by_name = {b.block_name: b.block_idx for b in reg.blocks}
            def call(command):
                with hooks.execution_region([by_name[n] for n in names], kind='full') if a.ordered else nullcontext():
                    return service.execute(command)
            clean, ids = [1, 4, 9, 6, 8, 3, 10], [1, 4, 9, 2, 8, 3, 10]
            for cut in (0, 1, 2):
                full_ref, donor = native(reference, torch.tensor([clean]), cut)
                full_control = call(dict(kind='forward', owner='B', ids=clean))
                import numpy as np
                full_output = torch.from_numpy(np.frombuffer(full_control['logits'], dtype=np.float32).copy()).reshape(full_control['shape'])
                full_control_exact = torch.equal(full_output, full_ref)
                before = streamer.stats['total_bytes_prefetched']
                call(dict(kind='donor', owner='A', cut=cut, ids=clean))
                full_bytes = streamer.stats['total_bytes_prefetched'] - before
                captured = call(dict(kind='capture', owner='A', cut=cut, ids=ids))
                for update, name in enumerate(UPDATES):
                    before = streamer.stats['total_bytes_prefetched']
                    value = call(dict(kind='resume', owner='A', handle=captured['handle'], update=name))
                    copied = streamer.stats['total_bytes_prefetched'] - before
                    import numpy as np
                    output = torch.from_numpy(np.frombuffer(value['logits'], dtype=np.float32).copy()).reshape(value['shape'])
                    expected, _ = native(reference, torch.tensor([ids]), cut, donor['hidden'][:, -1:, :], update)
                    row = {'slots': slots, 'cut': cut, 'update': name, 'full_bytes': full_bytes, 'ordered': a.ordered,
                           'full_control_exact': full_control_exact,
                           'skip_bytes': copied, 'actual_inner_visits': value['visits'], 'exact': torch.equal(output, expected)}
                    row['file'] = f'slots{slots}_cut{cut}_update{update}.pt'
                    torch.save({'output': output, 'reference': expected, 'full_output': full_output,
                                'full_reference': full_ref}, out / row['file'])
                    rows.append(row); print(json.dumps(row), flush=True)
                service.execute(dict(kind='close', owner='A'))
        finally: hooks.remove_hooks()
    write_json(out / 'result.json', {'rows': rows, 'correct': len(rows) == 27 and all(r['exact'] for r in rows),
        'scope': 'CPU ring-copy/substitution composition only; no GPU speed or prior-art novelty claim'})
    seal(out)
    return 0 if len(rows) == 27 and all(r['exact'] for r in rows) else 2


if __name__ == '__main__': raise SystemExit(main())
