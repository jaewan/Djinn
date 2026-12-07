"""NDIF-style sequential, stateless co-tenancy (stream B1; PAPER_PLAN 5, C3 baseline).

One process, one weight copy per model, one FIFO over all tenants, one unit at a time, nothing kept on the
server between units (related_work_20261130/A_remote_tensor_access.md: one request at a time per replica,
fresh runner per request). Hence:
- agent turn = one request: re-prefill the whole conversation (kept client-side, as an NDIF client resends
  it), then greedy-decode exactly output_tokens tokens with a KV cache that lives only inside the request;
- tensor step = one hooked forward; a stateful step recomputes its persistent prefix every time;
  capture: the hook layer's output on the step's positions is copied to host (the client's saved value);
  patch: the hook layer's output on the step's positions is REPLACED by a client-provided value of shape
  [1, n_positions, hidden] (0.01 * randn, seeded per (tenant, step) exactly as runners/djinn/runner.py draws
  it, cast to the model dtype); the last-position logits are returned.
Timestamps: 'first' is when the first token exists on the server (as if streamed; NDIF itself returns at the
end of a request, so this is favourable to the baseline). Logits are computed for the last position only.

Usage: python -m runners.ndif_style.runner --trace T --out R [--device cuda|cpu] [--tiny] [--budget-gb B]
"""
import argparse
import collections
import time

import torch

from runners import ballast
from runners.base import ReplayRunner
from runners.hf import load_model, sync
from workload.generate import int_seed
from workload.trace import clamp_ids, context_ids, synth_ids, unit_ids


class NdifStyleRunner(ReplayRunner):
    system = "ndif_style"

    def setup(self):
        self.client_activations = {}         # patchcache_20261202: the client's clean-run copies
        self.device = self.config.get("device", "cuda")
        self.models = {name: load_model(name, path, self.device, self.config.get("tiny", False))
                       for name, path in self.header["models"].items()}
        self.queue = collections.deque()
        mode, cap = self.config.get("prefix_cache", "none"), int(self.config.get("prefix_cache_bytes", 0) or 0)
        if mode != "none" and self.config.get("budget_bytes") and not cap:
            raise ValueError("a bounded run needs --prefix-cache-gb (0 would mean an unbounded cache)")
        if self.config.get("djinn_source"):
            import sys
            sys.path.insert(0, str(self.config["djinn_source"]))
        self.prefix_cache = PrefixCache(mode, cap, self.device,
                                        int(self.config.get("host_pool_bytes", 16 << 30)),
                                        read=self.config.get("prefix_read", "restore"))
        self.history = {}  # client-side conversation token ids per agent tenant (never on the "server")
        # Emulated client<->GPU link (runners/platform/link.py), charged on the client side: upload
        # before the request joins the FIFO, download after the reply, so the link never holds the GPU.
        self.link = None
        if self.config.get("link_mbps"):
            from runners.platform.link import Link, refuse_link_with_turns
            refuse_link_with_turns(self.units)
            self.link = Link(self.config["link_mbps"], self.config.get("link_latency_ms", 0.0), clock=self.clock)
        self._arrivals = []     # (eligible time, seq, unit) while the upload is on the link
        self._deliveries = []   # (arrival, seq, unit, completion args) while the reply is on the link
        self._ballast = None
        budget = self.config.get("budget_bytes")
        if budget and self.device.startswith("cuda"):
            nbytes = ballast.ballast_bytes(torch.cuda.mem_get_info()[1], budget)
            self.config["ballast_bytes"] = nbytes
            self._ballast = ballast.start(nbytes)
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

    def teardown(self):
        ballast.stop(self._ballast)

    def run_config(self):
        return {"device": self.device, "first_token_timing": "server-side, as if streamed",
                "dtype": str(next(iter(self.models.values())).dtype), "attention": "sdpa", "fifo": "global",
                "prefix_cache": self.config.get("prefix_cache", "none"),
                "prefix_cache_bytes": self.config.get("prefix_cache_bytes"),
                "patch_mode": self.config.get("patch_mode", "recompute"),
                "prefix_read": self.config.get("prefix_read", "restore"),
                "link_mbps": self.config.get("link_mbps"), "link_latency_ms": self.config.get("link_latency_ms", 0.0)}

    def gpu_name(self):
        return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"

    def memory_stats(self):
        m = super().memory_stats()
        if torch.cuda.is_available() and getattr(self, "device", "cpu").startswith("cuda"):
            m["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        if getattr(self, "prefix_cache", None) is not None:
            m["prefix_cache"] = dict(self.prefix_cache.stats)
        if getattr(self, "link", None) is not None:
            m["link"] = self.link.stats()
        return m

    def on_ready(self, unit):
        if self.link is None:
            self.queue.append(unit)
            return
        up, _down = self.wire_bytes(unit)
        import heapq
        heapq.heappush(self._arrivals, (self.link.transfer(up, "up", unit.ready), id(unit), unit))

    def _admit_arrivals(self):
        import heapq
        now = self.clock()
        while self._arrivals and self._arrivals[0][0] <= now:
            self.queue.append(heapq.heappop(self._arrivals)[2])
        # A reply completes when its download arrives; one still on the link at the run end
        # stays in flight and is written 'unfinished', as Djinn's would be (code review 7 Dec).
        while self._deliveries and self._deliveries[0][0] <= now:
            arrival, _seq, unit, status, first, tokens_out, detail = heapq.heappop(self._deliveries)
            super().complete(unit, status, arrival, first=first, tokens_out=tokens_out, detail=detail)

    def poll(self, deadline):
        if self.link is not None:
            self._admit_arrivals()
        if not self.queue:
            until = min([deadline] + [h[0][0] for h in (self._arrivals, self._deliveries) if h])
            wait = until - self.clock()
            if wait > 0:
                time.sleep(wait)
            return
        unit = self.queue.popleft()
        try:
            with torch.no_grad():
                (self.agent_turn if unit.kind == "turn" else self.tensor_step)(unit)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            self.complete(unit, "oom", self.clock(), detail=repr(e)[:200])
        except Exception as e:  # noqa: BLE001 - every failure is a recorded miss, the run continues
            self.complete(unit, "error", self.clock(), detail=repr(e)[:200])

    def wire_bytes(self, unit):
        """(up, down) bytes a remote client of this service would move for `unit`.

        The same quantities Djinn's wire carries: int64 token ids up; the last-position
        logits down (model dtype); inline patch values up (the client's copies); in
        mode 'inline' the clean step's captures of every layer down to the client.
        Agent turns are not modelled (link runs are tensor-step workloads)."""
        line = unit.line
        if unit.kind != "step":
            return 0, 0
        model = self.models[unit.tenant["model"]]
        hidden, vocab = model.config.hidden_size, model.config.vocab_size
        esize = next(model.parameters()).element_size()
        n = int(line["input_tokens"])
        # A stateless service is sent the whole prompt (prefix + new ids) every step; its
        # token-keyed prefix cache saves compute, not upload.
        up, down = 8 * (n + int(line.get("stateful_prefix_tokens") or 0)), vocab * esize
        inline = self.config.get("patch_mode", "recompute") == "inline"
        if line["capture"] == "patch":
            up += n * hidden * 2                      # the client's fp16 value
        elif line["capture"] == "output":
            down += n * hidden * esize                # the saved value returned
        elif line["capture"] == "patch_clean" and inline:
            up += len(patch_layers(line, model.config.num_hidden_layers)) * n * hidden * esize
        elif line["capture"] == "clean" and inline:
            down += model.config.num_hidden_layers * n * hidden * esize
        return up, down

    def complete(self, unit, status, end, first=None, tokens_out=None, detail=""):
        if getattr(self, "link", None) is not None and status == "ok" and end is not None:
            arrival = self.link.transfer(self.wire_bytes(unit)[1], "down", end)
            if arrival > self.clock():
                import heapq
                heapq.heappush(self._deliveries, (arrival, id(unit), unit, status, first, tokens_out, detail))
                return
            end = arrival
        super().complete(unit, status, end, first=first, tokens_out=tokens_out, detail=detail)

    def _vocab(self, model):
        return model.config.vocab_size

    def agent_turn(self, unit):
        from transformers import DynamicCache
        model = self.models[unit.tenant["model"]]
        vocab = self._vocab(model)
        tid, line = unit.tid, unit.line
        hist = self.history.get(tid) or clamp_ids(context_ids(unit.tenant, vocab), vocab)
        want = line.get("context_before_tokens", len(hist))
        if len(hist) >= want:
            hist = hist[:want]  # compaction in the trace, or a failed earlier turn
        else:
            hist = hist + synth_ids(f"{unit.tenant['rng_seed']}-pad-{unit.index}", want - len(hist), vocab)
        ids = hist + clamp_ids(unit_ids(unit.tenant, line, vocab), vocab)
        cache = DynamicCache()
        x = torch.tensor([ids], device=self.device)
        h = model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
        tok = int(model.lm_head(h[:, -1]).argmax(-1).item())
        first = self.clock()
        out = [tok]
        unit.first, unit.tokens_out = first, 1
        for _ in range(line["output_tokens"] - 1):
            if self.clock() >= self.t_end:
                return  # left in flight: logged as unfinished with its partial progress
            x = torch.tensor([[tok]], device=self.device)
            h = model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
            tok = int(model.lm_head(h[:, -1]).argmax(-1).item())
            out.append(tok)
            unit.tokens_out = len(out)
        end = self.clock()
        self.history[tid] = ids + out
        self.complete(unit, "ok", end, first=first, tokens_out=len(out))

    def tensor_step(self, unit):
        model = self.models[unit.tenant["model"]]
        vocab = self._vocab(model)
        line = unit.line
        new = clamp_ids(unit_ids(unit.tenant, line, vocab), vocab)
        prefix = clamp_ids(context_ids(unit.tenant, vocab), vocab) if line["stateful_prefix_tokens"] else []
        if line["capture"] in ("clean", "patch_clean"):
            return self.patching_step(unit, model, vocab, prefix, new)
        n = len(new)
        layers = model.model.layers
        saved = []
        if line["capture"] == "patch":
            g = torch.Generator().manual_seed(int_seed(unit.tenant["rng_seed"], "patch", unit.index) % (1 << 31))
            # client-side value, drawn in fp16 like the Djinn runner, then shipped to the model's device/dtype
            value = (0.01 * torch.randn(1, n, model.config.hidden_size, generator=g)).half().to(self.device,
                                                                                                model.dtype)

        def hook(mod, args, output):
            hs = output[0]
            if line["capture"] == "output":
                saved.append(hs[:, -n:].detach().to("cpu"))
                return None
            hs = hs.clone()
            hs[:, -n:] = value
            return (hs,) + tuple(output[1:])

        cached = None
        if prefix and self.prefix_cache.mode != "none":
            # The prefix's KV, kept (or recomputed and kept) by the service's cache; the hooked
            # forward then runs only the new tokens on a private copy of the cache metadata.
            cached = self.prefix_cache.get(cache_key(unit), lambda: _prefill_kv(model, prefix, self.device))
        # The cache is prepared before the hook is installed (as Djinn's server does): the
        # pipelined read declines layers that carry hooks, which only edit hidden states here.
        past = past_for(model, cached, len(new), self.device) if cached is not None else None
        handle = layers[line["hook_layer"] % len(layers)].register_forward_hook(hook)
        try:
            if cached is not None:
                x = torch.tensor([new], device=self.device)
                h = model.model(input_ids=x, past_key_values=past, use_cache=True).last_hidden_state
            else:
                x = torch.tensor([prefix + new], device=self.device)
                h = model.model(input_ids=x, use_cache=False).last_hidden_state
            if line["capture"] == "patch":
                saved.append(model.lm_head(h[:, -1]).to("cpu"))
            sync(self.device)
        finally:
            handle.remove()
        self.complete(unit, "ok", self.clock())


def cache_key(unit):
    """The prefix cache is keyed by content, as a KV-offloading cache (LMCache) keys it: tenants
    that share a prompt (trace 'prefix_group') share one entry."""
    g = unit.tenant.get("prefix_group")
    return unit.tid if g is None else ("group", g)


def _prefill_kv(model, prefix, device):
    """Legacy tuple of the prefix's per-layer (key, value) tensors."""
    out = model.model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
    kv = out.past_key_values
    return tuple(kv.to_legacy_cache() if hasattr(kv, "to_legacy_cache") else kv)


def _kv_bytes(kv):
    return sum(t.numel() * t.element_size() for pair in kv for t in pair)


def patch_layers(line, n_layers):
    """Layers a patching step touches: all for the clean step, [l, l + span) for a patched one."""
    if line["capture"] == "clean":
        return list(range(n_layers))
    return [i % n_layers for i in range(line["hook_layer"], line["hook_layer"] + line["span"])]


def clean_ids(tenant, vocab, n):
    """The clean run's new tokens: the tenant's step-0 ids (patchcache_20261202)."""
    return clamp_ids(unit_ids(tenant, {"kind": "step", "step": 0, "input_tokens": n}, vocab), vocab)


def _patching_step(self, unit, model, vocab, prefix, new):
    """patchcache_20261202. clean: capture every layer's output at the new positions and hand it to
    the client (CPU). patch_clean: patch layers [l, l + span) of a forward on this step's tokens with
    the clean run's activations, which mode 'recompute' recomputes in the same request (a second
    forward on the clean tokens), mode 'inline' takes from the client (patch_mode config), and mode
    'server' (B2, the engineer's bespoke service, confirm_h100_20261207) keeps on the service in
    pinned host memory: nothing crosses the wire but ids and logits, as for Djinn's stored patches."""
    line, n = unit.line, len(new)
    layers = model.model.layers
    which = patch_layers(line, len(layers))
    cached = (self.prefix_cache.get(cache_key(unit), lambda: _prefill_kv(model, prefix, self.device))
              if prefix and self.prefix_cache.mode != "none" else None)

    def forward(ids, hooks):
        past = past_for(model, cached, len(ids), self.device) if cached is not None else None
        handles = [layers[i].register_forward_hook(fn) for i, fn in hooks]
        try:
            if cached is not None:
                x = torch.tensor([ids], device=self.device)
                return model.model(input_ids=x, past_key_values=past, use_cache=True).last_hidden_state
            x = torch.tensor([prefix + ids], device=self.device)
            return model.model(input_ids=x, use_cache=False).last_hidden_state
        finally:
            for h in handles:
                h.remove()

    def keep(store, i, to_cpu):
        def hook(mod, args, output):
            store[i] = output[0][:, -n:].detach().to("cpu") if to_cpu else output[0][:, -n:].detach().clone()
        return hook
    if line["capture"] == "clean":
        caught = {}
        hidden = forward(new, [(i, keep(caught, i, True)) for i in which])
        if self.config.get("exact_patch_outputs"):
            _record_logits(unit, model, hidden)
        del hidden
        if self.config.get("patch_mode") == "server" and str(self.device).startswith("cuda"):
            caught = {i: v.pin_memory() for i, v in caught.items()}   # B2: the service's pinned host copy
        self.client_activations[unit.tid] = caught          # the client's copy (B2: the service's)
        sync(self.device)
        self.complete(unit, "ok", self.clock())
        return
    if self.config.get("patch_mode", "recompute") == "recompute":
        src = {}
        forward(clean_ids(unit.tenant, vocab, n), [(i, keep(src, i, False)) for i in which])
    else:
        held = self.client_activations[unit.tid]
        src = {i: held[i].to(self.device, model.dtype, non_blocking=True) for i in which}

    def patch(i):
        def hook(mod, args, output):
            hs = output[0].clone()
            hs[:, -n:] = src[i]
            return (hs,) + tuple(output[1:])
        return hook
    h = forward(new, [(i, patch(i)) for i in which])
    if self.config.get("exact_patch_outputs"):
        _record_logits(unit, model, h)
    else:
        model.lm_head(h[:, -1]).to("cpu")
    sync(self.device)
    self.complete(unit, "ok", self.clock())


NdifStyleRunner.patching_step = _patching_step


def _record_logits(unit, model, hidden):
    """Match the public HF last-row FP32 result on the bounded exact-output study."""
    import hashlib
    row = model.lm_head(hidden[:, -1:, :]).float().detach().cpu().contiguous().numpy()
    unit.visible = dict(sha256=hashlib.sha256(row).hexdigest(), dtype=str(row.dtype), shape=list(row.shape))


class HostPrefix:
    """A host-tier prefix read in place (B3): wraps the pinned per-layer (key, value) pairs."""

    def __init__(self, pairs):
        self.pairs = pairs


def past_for(model, cached, n_new, device):
    """The past_key_values a forward over n_new tokens uses: a private DynamicCache over a
    device-resident prefix, or, for a HostPrefix (B3), the layer-pipelined host read an
    engineer would copy from Djinn (djinn.server.probe_kv: the next layer's prefix is copied
    on a side stream while this layer computes; the new tokens are written in place)."""
    from transformers import DynamicCache
    if not isinstance(cached, HostPrefix):
        return DynamicCache.from_legacy_cache(cached)
    from djinn.server.probe_kv import prepare_probe_kv
    past = prepare_probe_kv(model, cached.pairs, n_new, device=device, host_backed=True)
    if past is cached.pairs:
        raise RuntimeError("pipelined host prefix read unavailable for this model/backend")
    return past


class PrefixCache:
    """Per-tenant prefix-KV cache of the hook service (statetenant_20261130 baselines).

    mode 'none': no cache (stateless, the original NDIF-style semantics).
    mode 'drop': LRU on the device; an evicted prefix is discarded and recomputed on the next miss.
    mode 'host': LRU on the device with a write-through host tier (what a KV-offloading cache such as
                 LMCache does): the first eviction copies the prefix to pinned host memory; the prefix
                 never changes, so later evictions only drop the device copy and a miss copies it back.
                 Host bytes are capped at host_capacity (beyond it the entry is dropped instead).
    capacity: device bytes for cached prefixes (0 = unbounded). A prefix larger than the capacity is
    computed for the step but not cached.
    """

    def __init__(self, mode, capacity, device, host_capacity=16 << 30, read="restore"):
        if mode not in ("none", "drop", "host"):
            raise ValueError(f"unknown prefix cache mode {mode!r}")
        if read not in ("restore", "pipelined"):
            raise ValueError(f"unknown prefix read {read!r}")
        self.mode, self.capacity, self.device, self.read = mode, int(capacity), device, read
        self.host_capacity = int(host_capacity)
        self.gpu = collections.OrderedDict()   # tid -> kv tuple on the device (LRU order)
        self.host = {}                          # tid -> kv tuple in pinned host memory (write-through)
        self.stats = {"hits": 0, "computed": 0, "restored": 0, "dropped": 0, "offloaded": 0,
                      "uncached_oversize": 0, "read_in_place": 0}

    def _used(self):
        return sum(_kv_bytes(kv) for kv in self.gpu.values())

    def _host_used(self):
        return sum(_kv_bytes(kv) for kv in self.host.values())

    def _cuda(self):
        return str(self.device).startswith("cuda")

    def _make_room(self, need):
        while self.capacity and self.gpu and self._used() + need > self.capacity:
            victim, kv = self.gpu.popitem(last=False)
            if self.mode == "host" and victim not in self.host:
                if self._host_used() + _kv_bytes(kv) <= self.host_capacity:
                    self.host[victim] = tuple(tuple(t.to("cpu", non_blocking=True) if not self._cuda()
                                                    else t.to("cpu", non_blocking=True).pin_memory()
                                                    for t in pair) for pair in kv)
                    if self._cuda():
                        torch.cuda.synchronize()
                    self.stats["offloaded"] += 1
                else:
                    self.stats["dropped"] += 1
            elif self.mode == "drop":
                self.stats["dropped"] += 1
            del kv

    def get(self, tid, compute):
        if tid in self.gpu:
            self.gpu.move_to_end(tid)
            self.stats["hits"] += 1
            return self.gpu[tid]
        if tid in self.host and self.read == "pipelined":
            # B3: a host hit is read in place, layer by layer, during the forward
            # (HostPrefix), never restored whole; the device cache keeps its entries.
            self.stats["read_in_place"] += 1
            return HostPrefix(self.host[tid])
        if tid in self.host:
            host = self.host[tid]                       # kept: write-through, the prefix never changes
            need = _kv_bytes(host)
            if self.capacity and need > self.capacity:
                self.stats["uncached_oversize"] += 1
                return tuple(tuple(t.to(self.device, non_blocking=True) for t in pair) for pair in host)
            self._make_room(need)
            kv = tuple(tuple(t.to(self.device, non_blocking=True) for t in pair) for pair in host)
            self.stats["restored"] += 1
        else:
            # Evict BEFORE computing (red team R3): the prefill's own activations and the new
            # prefix must fit next to what stays cached. All prefixes have one size in this
            # workload, so the size of a cached one is the expected size of the new one.
            expected = max((_kv_bytes(v) for v in list(self.gpu.values()) + list(self.host.values())),
                           default=0)
            if self.capacity and expected and expected <= self.capacity:
                self._make_room(expected)
            kv = compute()
            self.stats["computed"] += 1
            need = _kv_bytes(kv)
            if self.capacity and need > self.capacity:
                self.stats["uncached_oversize"] += 1
                return kv
            self._make_room(need)
        self.gpu[tid] = kv
        return kv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="random 2-layer Llama per model (CPU smoke tests)")
    ap.add_argument("--budget-gb", type=float, default=None, help="GPU budget B; a ballast holds total - B")
    ap.add_argument("--duration", type=float, default=None, help="override the trace duration (smoke)")
    ap.add_argument("--prefix-cache", default="none", choices=["none", "drop", "host"])
    ap.add_argument("--prefix-cache-gb", type=float, default=0.0, help="device bytes for cached prefixes (0 = unbounded)")
    ap.add_argument("--host-pool-gb", type=float, default=16.0, help="host tier cap of the 'host' cache mode")
    ap.add_argument("--patch-mode", default="recompute", choices=["recompute", "inline", "server"],
                    help="patchcache_20261202: where a patched step's clean activations come from")
    ap.add_argument("--stop-on-stall", action="store_true",
                    help="end the run at the first post-warm-up minute with no successful step (runners/base.py)")
    ap.add_argument("--link-mbps", type=float, default=None,
                    help="emulated client<->GPU link (runners/platform/link.py); default: none (in-process)")
    ap.add_argument("--link-latency-ms", type=float, default=0.0, help="one-way latency of the emulated link")
    ap.add_argument("--prefix-read", default="restore", choices=["restore", "pipelined"],
                    help="B3: read a host-tier prefix in place, layer-pipelined (Djinn's probe_kv), not restore it")
    ap.add_argument("--djinn-source", default=None, help="Djinn source tree for --prefix-read pipelined")
    a = ap.parse_args(argv)
    cfg = {"device": a.device, "prefix_read": a.prefix_read, "djinn_source": a.djinn_source, "tiny": a.tiny, "prefix_cache": a.prefix_cache, "patch_mode": a.patch_mode,
           "link_mbps": a.link_mbps, "link_latency_ms": a.link_latency_ms, "stop_on_stall": a.stop_on_stall,
           "prefix_cache_bytes": int(a.prefix_cache_gb * (1 << 30)),
           "host_pool_bytes": int(a.host_pool_gb * (1 << 30))}
    if a.budget_gb:
        cfg["budget_bytes"] = int(a.budget_gb * (1 << 30))
    if a.duration:
        cfg["duration_s"] = a.duration
    NdifStyleRunner(a.trace, a.out, cfg).run()


if __name__ == "__main__":
    main()
