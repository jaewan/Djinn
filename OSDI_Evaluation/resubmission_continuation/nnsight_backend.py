"""Named comparator: NNsight local + Accelerate + our serialized socket wrapper.

This is NOT the NDIF service. Checkpoints/ids/donors live in this wrapper's CPU
dictionary; NNsight supplies capture/intervention/skip, Accelerate weight offload.
No Djinn continuation, store or ring code is imported by this backend.
"""
from contextlib import ExitStack
import json
import time
import torch
import transformers
import nnsight
from nnsight_qualification import capture, resume, layers

UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')


class Service:
    hooks = None
    def __init__(self, model):
        self.model, self.states, self.donors, self.counter = model, {}, {}, 0
        self.kind = model.config.model_type
        self.device = torch.device('cuda' if next(model.parameters()).is_cuda else 'cpu')
        self.wrapped = nnsight.NNsight(model)
        self.blocks = self.wrapped.transformer.h if self.kind == 'gpt2' else self.wrapped.model.decoder.layers
        self.raw_blocks = list(layers(model))
        self.placement_info = {'backend': 'NNsight 0.7 + Accelerate auto + custom CPU-state/socket wrapper',
            'device_map': getattr(model, 'hf_device_map', None),
            'versions': {k: __import__('importlib.metadata', fromlist=['version']).version(k)
                         for k in ('nnsight', 'transformers', 'accelerate', 'torch')}}

    def stats(self, owner):
        states = [v for (o, _), v in self.states.items() if o == owner]
        donors = [v for (o, _), v in self.donors.items() if o == owner]
        return {'checkpoints': len(states), 'donor_entries': len(donors),
            'host_bytes': sum(t.numel() * t.element_size() for s in states for t in (s['hidden'], s['ids']))
                          + sum(t.numel() * t.element_size() for t in donors), 'device_bytes': 0}

    @torch.no_grad()
    def execute(self, c):
        owner, kind = c.get('owner', ''), c['kind']
        if kind in ('stats', 'park'):
            if kind == 'park' and (owner, c['handle']) not in self.states: raise KeyError('missing/foreign checkpoint')
            return self.stats(owner)  # capture already retained its state on CPU
        if kind == 'compute': return {'ack': True}  # working copy restore charged to resume
        if kind == 'close':
            for table in (self.states, self.donors):
                for key in [k for k in table if k[0] == owner]: del table[key]
            return self.stats(owner)
        visits = []
        with ExitStack() as stack:
            for index, block in enumerate(self.raw_blocks):
                target = block.attn.c_attn if self.kind == 'gpt2' else block.self_attn.q_proj
                stack.callback(target.register_forward_pre_hook(lambda _m, _a, i=index: visits.append(i)).remove)
            response = {}
            if kind == 'resume':
                state = self.states[(owner, c['handle'])]
                update = UPDATES.index(c['update'])
                output = resume(self.wrapped, self.blocks, state['ids'].to(self.device), state['cut'], state['hidden'],
                    self.donors[(owner, state['cut'])], update, state['tuple_output'])
            else:
                ids = torch.tensor([c['ids']], device=self.device)
                if kind in ('donor', 'capture'):
                    # Determine native block output type from pinned Transformers
                    # architecture source, then assert it against the first trace.
                    form = []
                    stack.callback(self.raw_blocks[c['cut']].register_forward_hook(lambda _m, _a, o: form.append(isinstance(o, tuple))).remove)
                    output, value = capture(self.wrapped, self.blocks, ids, c['cut'])
                    if len(form) != 1: raise RuntimeError('capture boundary not observed exactly once')
                    if kind == 'donor': self.donors[(owner, c['cut'])] = value[:, -1:, :].clone()
                    else:
                        handle = f'nn-{self.counter}'; self.counter += 1
                        self.states[(owner, handle)] = {'hidden': value, 'ids': ids.cpu(), 'cut': c['cut'], 'tuple_output': form[0]}
                        response['handle'] = handle
                elif kind == 'forward':
                    output = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True).logits.cpu()
                else: raise ValueError('unsupported operation')
            output = output.contiguous()
            return {**response, 'logits': output.numpy().tobytes(), 'shape': list(output.shape),
                'dtype': str(output.dtype).split('.')[-1], 'visits': visits,
                'weight_bytes': None, 'weight_bytes_scope': 'measured in separate qualification, not this timed wrapper'}

    def episode(self, c):
        owner, cut = c['owner'], c['cut']; replies, times = {}, {}
        def call(name, **kw):
            started = time.perf_counter_ns(); response = self.execute(kw)
            times[name] = (time.perf_counter_ns() - started) / 1e6
            return response
        replies['donor'] = call('donor', kind='donor', owner=owner, cut=cut, ids=c['clean_ids'])
        replies['capture'] = call('capture', kind='capture', owner=owner, cut=cut, ids=c['corrupt_ids'])
        handle = replies['capture']['handle']
        replies['parked'] = call('park_initial', kind='park', owner=owner, handle=handle)
        replies['B'] = call('B', kind='forward', owner='B', ids=c['clean_ids'])
        for update in UPDATES:
            call('compute_' + update, kind='compute', owner=owner)
            replies[update] = call(update, kind='resume', owner=owner, handle=handle, update=update)
            call('park_' + update, kind='park', owner=owner, handle=handle)
        replies['closed'] = call('close_A', kind='close', owner=owner)
        replies['B_closed'] = call('close_B', kind='close', owner='B')
        return {'replies': replies, 'worker_ms': times}


def build(scope, reference, ring_gib=37):
    root = json.loads((scope / 'environment.json').read_text())['model_snapshot']
    model = transformers.AutoModelForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.float16,
        attn_implementation='eager', device_map='auto', max_memory={0: int(ring_gib * 1024**3), 'cpu': 112 * 1024**3}).eval()
    return Service(model)
