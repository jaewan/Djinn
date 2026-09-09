"""Independent named NNsight head-patching comparator (not the NDIF service).

One capture per role retains the required checkpoints on CPU or device. Independent patches
may share a batch, and NNsight skips the unnecessary prefix. No Djinn runtime,
store, ring, suffix adapter, or reference implementation is imported here.
"""
import torch
import nnsight


class Service:
    def __init__(self, model, *, state_placement='cpu'):
        if model.config.model_type != 'gpt2':
            raise ValueError('named GPT-2 adapter only')
        self.model = model
        self.wrapped = nnsight.NNsight(model)
        self.blocks = self.wrapped.transformer.h
        self.states = {}
        self.counter = 0
        self.device = next(model.parameters()).device
        if state_placement not in ('cpu', 'device'):
            raise ValueError('unknown retained-state placement')
        self.state_device = torch.device('cpu') if state_placement == 'cpu' else self.device

    @torch.no_grad()
    def capture(self, owner, ids, role, layers, score_ids=None):
        if role not in ('donor', 'recipient') or not layers:
            raise ValueError('invalid capture role/layers')
        tokens = torch.tensor([ids], device=self.device)
        saved, forms = {}, []
        probe = self.model.transformer.h[0].register_forward_hook(
            lambda _m, _a, output: forms.append(isinstance(output, tuple)))
        try:
            with self.wrapped.trace(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                    use_cache=False, return_dict=True):
                for layer in layers:
                    if role == 'donor':
                        saved[layer] = self.blocks[layer].attn.c_proj.input[:, -1, :].save()
                    else:
                        saved[layer] = self.blocks[layer].input.save()
                if score_ids is not None:
                    self.wrapped.lm_head.input = self.wrapped.lm_head.input[:, -1:, :]
                output = self.wrapped.output.logits.save()
        finally:
            probe.remove()
        if len(forms) != 1:
            raise RuntimeError('capture did not execute exactly once')
        values = {layer: value.detach().to(self.state_device, copy=True) for layer, value in saved.items()}
        handle = f'head-nn-{self.counter}'
        self.counter += 1
        self.states[(owner, handle)] = dict(role=role, values=values, ids=tokens.cpu(), tuple_output=forms[0])
        return self._scores(output, score_ids), handle

    @staticmethod
    def _scores(output, score_ids):
        return (output[:, -1, score_ids] if score_ids is not None else output).detach().cpu()

    @torch.no_grad()
    def resume(self, owner, handle, donor, patches, score_ids=None, schedule='fixed'):
        if type(schedule) is not str or schedule not in ('fixed', 'growing'):
            raise ValueError('unknown head schedule')
        if schedule == 'growing':
            layers, heads = len(self.blocks), self.model.config.n_head
            if (score_ids is None or any(len(patch) != 1 for patch in patches) or
                    len(patches) != layers*heads or
                    {tuple(patch[0]) for patch in patches} != {(l, h) for l in range(layers) for h in range(heads)}):
                raise ValueError('growing requires complete singleton map and score endpoint')
            state, source = self.states[(owner, handle)], self.states[(owner, donor)]
            if any(l not in state['values'] or l not in source['values'] for l in range(layers)):
                raise ValueError('missing growing prefix or donor')
            from wavefront_nnsight import resume
            return resume(self, owner, handle, donor, patches, score_ids)
        state, source = self.states[(owner, handle)], self.states[(owner, donor)]
        if state['role'] != 'recipient' or source['role'] != 'donor' or not patches:
            raise ValueError('invalid state roles/patches')
        sites = {tuple(site) for patch in patches for site in patch}
        start = min((layer for layer, _ in sites), default=min(state['values']))
        width = self.model.config.n_embd // self.model.config.n_head
        if any(layer not in source['values'] or not 0 <= head < self.model.config.n_head
               for layer, head in sites):
            raise ValueError('invalid patch site')
        prefix = state['values'][start].to(self.device).expand(len(patches), -1, -1).clone()
        values = {layer: source['values'][layer].to(self.device) for layer, _ in sites}
        tokens = state['ids'].to(self.device).repeat(len(patches), 1)
        replacement = (prefix,) if state['tuple_output'] else prefix
        edits = {}
        for row, patch in enumerate(patches):
            for layer, head in patch:
                edits.setdefault(layer, []).append((row, head))
        with self.wrapped.trace(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                use_cache=False, return_dict=True):
            for layer in range(start):
                self.blocks[layer].skip(replacement)
            self.blocks[start].input = prefix
            # NNsight follows provider execution order, not patch-list order.
            for layer in sorted(edits):
                positions = edits[layer]
                value = self.blocks[layer].attn.c_proj.input.clone()
                for row, head in positions:
                    value[row, -1, head*width:(head+1)*width] = values[layer][0, head*width:(head+1)*width]
                self.blocks[layer].attn.c_proj.input = value
            if score_ids is not None:
                self.wrapped.lm_head.input = self.wrapped.lm_head.input[:, -1:, :]
            output = self.wrapped.output.logits.save()
        return self._scores(output, score_ids)

    def close(self, owner):
        for key in [key for key in self.states if key[0] == owner]:
            del self.states[key]
        return self.stats(owner)

    def stats(self, owner):
        states = [state for (o, _), state in self.states.items() if o == owner]
        values = [value for state in states for value in [state['ids'], *state['values'].values()]]
        return {'records': len(states),
                'host_bytes': sum(v.numel()*v.element_size() for v in values if v.device.type == 'cpu'),
                'device_state_bytes': sum(v.numel()*v.element_size() for v in values if v.device.type == 'cuda')}
