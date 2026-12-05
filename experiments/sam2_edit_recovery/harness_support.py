"""Test-only instrumentation shared by the two independently written workers.

This module runs *inside* each worker process. It hashes logits where SAM
produces them; the client protocol transfers masks, never full logits. The
fault gates are externally controlled and use events rather than sleeps.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import threading
import time


class InjectedFault(RuntimeError):
    """A deliberately injected, non-committing execution failure."""


class Hooks:
    def __init__(self, log_path: str | Path, *, enabled=True):
        self.enabled = enabled
        self.log_path = Path(log_path)
        self.lock = threading.RLock()
        self.local = threading.local()
        self.gates = {}
        self.sequence = 0

    @contextmanager
    def scope(self, session_id, attempt, op, offer_id=None):
        previous = getattr(self.local, "identity", None)
        self.local.identity = {"session_id": session_id, "attempt": attempt, "op": op, "offer_id": offer_id}
        try:
            yield
        finally:
            self.local.identity = previous

    def event(self, name, data=None):
        if not self.enabled and name != "benchmark_gpu_allocation":
            return
        identity = getattr(self.local, "identity", None) or {}
        with self.lock:
            self.sequence += 1
            record = {"sequence": self.sequence, "monotonic_ns": time.monotonic_ns(),
                      "event": name, **identity, **(data or {})}
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def capture(self, frame, object_id, logits, phase):
        if not self.enabled:
            return
        source_device = str(logits.device)
        harness_logit_d2h_bytes = (int(logits.numel()) * int(logits.element_size())
                                   if logits.device.type == "cuda" else 0)
        value = logits.detach().cpu().contiguous()
        # Upstream returns either [H,W] or a single-object [1,1,H,W].
        if value.ndim > 2:
            value = value.squeeze()
        if value.ndim != 2:
            raise ValueError(f"expected one 2-D mask, got {tuple(value.shape)}")
        array = value.numpy()
        mask = (array > 0).astype("uint8")
        self.event("logits", {"phase": phase, "frame": int(frame),
                              "object_id": int(object_id), "shape": list(array.shape),
                              "dtype": str(value.dtype),
                              "logit_source_device": source_device,
                              "harness_logit_d2h_bytes": harness_logit_d2h_bytes,
                              "logit_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                              "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()})

    def arm(self, session_id, attempt, stage, action):
        if stage not in {"post_prompt", "candidate"} or action not in {"abort", "pause"}:
            raise ValueError("invalid fault gate")
        key = (session_id, attempt, stage)
        with self.lock:
            if key in self.gates:
                raise ValueError("gate already exists")
            self.gates[key] = {"action": action, "consumed": False, "reached": threading.Event(),
                               "release": threading.Event()}

    def wait_reached(self, session_id, attempt, stage, timeout):
        with self.lock:
            gate = self.gates[(session_id, attempt, stage)]
        return gate["reached"].wait(timeout)

    def release(self, session_id, attempt, stage):
        with self.lock:
            gate = self.gates[(session_id, attempt, stage)]
        gate["release"].set()

    def point(self, stage):
        identity = getattr(self.local, "identity", None) or {}
        key = (identity.get("session_id"), identity.get("attempt"), stage)
        with self.lock:
            gate = self.gates.get(key)
            if gate is None or gate["consumed"]:
                return
            if gate["action"] == "abort":
                gate["consumed"] = True
        self.event("fault_reached", {"stage": stage, "action": gate["action"]})
        gate["reached"].set()
        if gate["action"] == "abort":
            raise InjectedFault(f"injected failure at {stage}")
        if not gate["release"].wait(120):
            raise InjectedFault(f"unreleased event barrier at {stage}")
        self.event("fault_released", {"stage": stage})

    def instrument(self, predictor):
        """Count actual upstream calls, including decoder work on failures."""
        original_forward = predictor.sam_mask_decoder.forward
        original_frame = predictor._run_single_frame_inference
        original_edit = predictor.add_new_points_or_box
        original_track = predictor.propagate_in_video

        def forward(*args, **kwargs):
            self.event("decoder_call")
            return original_forward(*args, **kwargs)

        def frame(*args, **kwargs):
            ident = getattr(self.local, "identity", None) or {}
            if ident.get("op") == "edit" and kwargs.get("point_inputs") is not None:
                # SAM has just updated point_inputs_per_obj and removed any
                # existing mask prompt before this exact call boundary.
                self.point("post_prompt")
            self.event("single_frame_inference", {"frame": kwargs.get("frame_idx")})
            return original_frame(*args, **kwargs)

        def edit(*args, **kwargs):
            self.event("upstream_edit")
            return original_edit(*args, **kwargs)

        def track(*args, **kwargs):
            self.event("upstream_track_start")
            try:
                yield from original_track(*args, **kwargs)
            finally:
                self.event("upstream_track_end")

        predictor.sam_mask_decoder.forward = forward
        predictor._run_single_frame_inference = frame
        predictor.add_new_points_or_box = edit
        predictor.propagate_in_video = track
