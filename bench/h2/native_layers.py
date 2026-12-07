"""Retained native control using the same qualified, portable HF cache primitive as Djinn."""
from djinn.server.probe_kv import HostProbeKV, ProbeKV, prepare_probe_kv
from runners import native_retained


class LayerOwner(native_retained.H2Owner):
    def run(self, inputs, meta):
        # The owner has one serial execution thread. Prefix-open and append
        # never acquire this immutable-read context.
        key = self.sessions.get(meta.get("session_id"))
        self.read_context = (key, inputs["input_ids"].shape[-1]) if meta.get("kv_probe") and key else None
        try:
            return super().run(inputs, meta)
        finally:
            self.read_context = None

    def kv(self, key):
        p = self.prefixes[key]
        if self.read_context and self.read_context[0] == key and p.device is None and p.host is not None:
            view = prepare_probe_kv(self.model, p.host, self.read_context[1], device=self.device, host_backed=True)
            if isinstance(view, HostProbeKV):
                self.prefixes.move_to_end(key)
                self.work["host_layer_reads"] += 1
                self.work["host_kv_image_bytes_requested"] += sum(t.nbytes for pair in p.host for t in pair)
                return view
        return super().kv(key)

    def _suffix_cache(self, kv, ids):
        if isinstance(kv, HostProbeKV):
            return kv
        # The cache is resolved before the client's post-layer activation hooks
        # are installed. Other user hooks still trigger the primitive's stock fallback.
        view = prepare_probe_kv(self.model, kv, ids.shape[-1], device=self.device)
        if isinstance(view, ProbeKV):
            self.work["device_layer_reads"] += 1
            return view
        self.work["stock_kv_forwards"] += 1
        return super()._suffix_cache(kv, ids)

    def room(self, key):
        moved = super().room(key)
        self.work["oom_retries" if moved else "oom_unrecovered"] += 1
        return moved
