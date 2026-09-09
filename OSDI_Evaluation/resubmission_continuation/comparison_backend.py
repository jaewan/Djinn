"""Capable independent retained-state worker with a shared weight backend.

Sharing the optimized ring is deliberate: this comparator removes an offloader
implementation gap as a spurious Djinn advantage. Checkpoint/context/suffix code
is baseline.py, not Djinn's continuation adapter. This is not branded as FlexGen,
NNsight, or an unmodified third-party service.
"""
from contextlib import ExitStack, nullcontext
import json
import time
import torch
from transformers import AutoModelForCausalLM
from baseline import RetainedWorker

UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')


class Service:
    def __init__(self, model, identity, hooks=None):
        self.model, self.hooks = model, hooks
        self.worker = RetainedWorker(model, identity)
        self.worker.device = hooks.ring_buffer.buffer.device if hooks else next(model.parameters()).device
        self.donors, self.inputs = {}, {}
        self.names = []
        if hooks:
            reg = hooks.ring_buffer.registrations[hooks.model_id]
            # Named baseline schedule, independently checked by the oracle's
            # observed trace; no runtime reference outputs are consulted.
            self.by_name = {b.block_name: b.block_idx for b in reg.blocks}

    def region(self, cut=None):
        if not self.hooks: return nullcontext()
        names = self.names
        if cut is not None:
            prefix = ('model.decoder.layers.' if self.worker.kind == 'opt' else 'transformer.h.') + str(cut)
            last = max(i for i, n in enumerate(names) if n == prefix or n.startswith(prefix + '.'))
            names = names[last + 1:]
        return self.hooks.execution_region([self.by_name[n] for n in names], kind='full' if cut is None else 'suffix')

    def stats(self, owner):
        return {**self.worker.stats(owner), 'donor_entries': sum(k[0] == owner for k in self.donors),
                'donor_host_bytes': sum(v.numel() * v.element_size() for k, v in self.donors.items() if k[0] == owner)}

    @torch.no_grad()
    def execute(self, c):
        kind, owner = c['kind'], c.get('owner', '')
        if kind == 'stats': return self.stats(owner)
        if kind == 'close':
            self.worker.close(owner)
            for table in (self.donors, self.inputs):
                for key in [k for k in table if k[0] == owner]: del table[key]
            return self.stats(owner)
        if kind == 'compute': return {'ack': True}  # restoration is charged inside resume
        if kind == 'park': return self.worker.park(owner, c['handle'])
        visits = []
        count = self.hooks.streamer.stats['total_bytes_prefetched'] if self.hooks else 0
        with ExitStack() as stack:
            for i, block in enumerate(self.worker.blocks):
                stack.callback(block.register_forward_pre_hook(lambda _m, _a, i=i: visits.append(i)).remove)
            if kind == 'resume':
                checkpoint = self.worker._get(owner, c['handle'])
                if c.get('recompute', False):
                    ids, extra = self.inputs[(owner, c['handle'])]
                    ids = ids.to(self.worker.device)
                    extra = {k: v.to(self.worker.device) for k, v in extra.items()}
                    update = c['update']
                    if update not in UPDATES: raise ValueError('unsupported recomputation update')
                    def replace(_m, _a, out):
                        if update == 'identity': return out
                        value = out[0].clone()
                        donor = self.donors[(owner, checkpoint.cut)].to(value.device)
                        width = value.shape[-1] if update == 'donor_all_channels' else value.shape[-1] // 2
                        value[:, -1, :width].copy_(donor[:, 0, :width])
                        return (value,) + out[1:]
                    stack.callback(self.worker.blocks[checkpoint.cut].register_forward_hook(replace).remove)
                    with self.region():
                        output = self.worker.forward(ids, **extra)
                else:
                    with self.region(checkpoint.cut):
                        output = self.worker.resume(owner, c['handle'], update=c['update'],
                            donor=self.donors.get((owner, checkpoint.cut)))
                response = {}
            else:
                ids = torch.tensor([c['ids']], dtype=torch.long, device=self.worker.device)
                extra = {'attention_mask': torch.ones_like(ids)}
                if self.worker.kind != 'opt': extra['position_ids'] = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
                if kind == 'donor':
                    def capture(_m, _a, out):
                        self.donors[(owner, c['cut'])] = out[0][:, -1:, :].detach().to('cpu', copy=True)
                    stack.callback(self.worker.blocks[c['cut']].register_forward_hook(capture).remove)
                    with self.region(): output = self.worker.forward(ids, **extra)
                    response = {}
                elif kind == 'capture':
                    with self.region(): output, handle = self.worker.capture(owner, ids, c['cut'], **extra)
                    if c.get('retain_inputs', False):
                        self.inputs[(owner, handle)] = (ids.cpu(), {k: v.cpu() for k, v in extra.items()})
                    response = {'handle': handle}
                elif kind == 'forward':
                    with self.region(): output = self.worker.forward(ids, **extra)
                    response = {}
                else: raise ValueError('unknown operation')
            cpu = output.detach().cpu().contiguous()
            response.update(logits=cpu.numpy().tobytes(), shape=list(cpu.shape), dtype=str(cpu.dtype).split('.')[-1],
                visits=visits, weight_bytes=(self.hooks.streamer.stats['total_bytes_prefetched'] - count if self.hooks else 0))
            return response

    def episode(self, c):
        owner, cut = c['owner'], c['cut']; replies = {}; times = {}
        def invoke(name, **kw):
            start = time.perf_counter_ns(); value = self.execute(kw)
            times[name] = (time.perf_counter_ns() - start) / 1e6
            return value
        replies['donor'] = invoke('donor', kind='donor', owner=owner, cut=cut, ids=c['clean_ids'])
        replies['capture'] = invoke('capture', kind='capture', owner=owner, cut=cut, ids=c['corrupt_ids'], retain_inputs=c.get('recompute', False))
        handle = replies['capture']['handle']
        replies['parked'] = invoke('park_initial', kind='park', owner=owner, handle=handle)
        replies['B'] = invoke('B', kind='forward', owner='B', ids=c['clean_ids'])
        for update in UPDATES:
            invoke('compute_' + update, kind='compute', owner=owner)
            replies[update] = invoke(update, kind='resume', owner=owner, handle=handle, update=update,
                recompute=c.get('recompute', False))
            invoke('park_' + update, kind='park', owner=owner, handle=handle)
        replies['closed'] = invoke('close_A', kind='close', owner=owner)
        replies['B_closed'] = invoke('close_B', kind='close', owner='B')
        return {'replies': replies, 'worker_ms': times}


def build(scope, reference, ring_gib=37):
    from pathlib import Path
    protocol = json.loads((scope / 'protocol.json').read_text())
    root = json.loads((scope / 'environment.json').read_text())['model_snapshot']
    model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='eager', low_cpu_mem_usage=True).eval()
    if protocol['model'].get('architecture', 'gpt2') != 'opt':
        return Service(model.cuda(), protocol['model']['revision'])
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    from djinn.backend.runtime.weight_streamer import WeightStreamer
    from djinn.backend.runtime.weight_hooks import RingBufferHookManager
    ring = WeightRingBuffer(int(ring_gib * 1024**3), 'cuda', streaming_slots=2, slot_sizing='exact')
    reg = ring.register_model('baseline', model.state_dict())
    hooks = RingBufferHookManager(model, ring, 'baseline', streamer=WeightStreamer(ring, device=torch.device('cuda')))
    hooks.install_hooks()
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False): module._buffers[name] = buffer.cuda()
    service = Service(model, protocol['model']['revision'], hooks)
    decoder = model.model.decoder
    service.names = ['model.decoder.embed_tokens', 'model.decoder.embed_positions']
    if decoder.project_in is not None: service.names += ['model.decoder.project_in']
    service.names += [f'model.decoder.layers.{i}' for i in range(len(decoder.layers))]
    if decoder.final_layer_norm is not None: service.names += ['model.decoder.final_layer_norm']
    if decoder.project_out is not None: service.names += ['model.decoder.project_out']
    service.names += ['lm_head']
    if set(service.names) != set(service.by_name): raise RuntimeError('baseline native schedule does not cover its ring')
    return service
