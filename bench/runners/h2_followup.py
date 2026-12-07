"""Matched C5 driver. Every decision and every delivered last-token row has a receipt."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys

import torch

from runners.djinn.runner import DjinnRunner, parked_ticket, raw_rpc
from runners.ndif_style.runner import patch_layers
from workload.models import MODELS, resolve_snapshot
from workload.trace import clamp_ids, context_ids, unit_ids

MODES = ("observe", "wait", "joined", "parked_read", "auto", "profile-forced", "forced-stock",
         "on_refusal", "observe-enabled", "parked-layered",
         "native-retained", "native-recompute", "native-layer")
RETRYABLE_PHASE = {"RESOURCE_EXHAUSTED", "SESSION_BUSY", "REQUEST_LIFETIME_SESSION_BUSY"}
CLEAN_RETRY = RETRYABLE_PHASE | {"PROBE_REQUIRES_RESIDENT_KV"}
ISOLATED = 0.18187003955245018
STRICT = 2 * ISOLATED


def admission_code(code, message):
    # The model RPC wraps this specific pre-hold refusal; SIGNAL_PHASE can
    # return the same code directly. Preserve all other admission refusals.
    if code == "REQUEST_ADMISSION_REFUSED" and message == "REQUEST_LIFETIME_SESSION_BUSY":
        return "REQUEST_LIFETIME_SESSION_BUSY"
    return code


class Refusal(Exception):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = admission_code(code, message)


def wait_budget(ready, now):
    return min(0.020, max(0, ready + STRICT - ISOLATED - now))


def fingerprint(result, vocab):
    value = result.get("logits", result.get("output")) if isinstance(result, dict) else result
    if not isinstance(value, torch.Tensor) or value.shape != (1, 1, vocab) or value.dtype != torch.float32:
        raise ValueError(f"wrong visible logits: {type(value)}, {getattr(value, 'shape', None)}, {getattr(value, 'dtype', None)}")
    array = value.detach().cpu().contiguous().numpy()
    return {"sha256": hashlib.sha256(array).hexdigest(), "shape": list(array.shape), "dtype": str(array.dtype)}


class FollowupRunner(DjinnRunner):
    def setup(self):
        arm = self.config["mode"]
        if arm in ("auto", "profile-forced"):
            self.config["step_mode"] = "auto"
        elif arm == "forced-stock":
            # The original H100 forced route, including its stock clean-capture KV layout.
            self.config.update(step_mode="parked_read", patch_read="transient",
                               compute_persistent="deferred", memory_wait_ms=400)
        self.header = dict(self.header, models={name: str(resolve_snapshot(path))
                                                for name, path in self.header["models"].items()})
        self.mode = {"observe-enabled": "observe", "parked-layered": "parked_read",
                     "profile-forced": "parked_read", "forced-stock": "parked_read"}.get(arm, arm)
        self.native = self.mode.startswith("native-")
        self.system = self.mode if self.native else "djinn"
        self.tickets.clear()
        self.versions = {}
        # All study arms use the same bounded host capture pool.
        self.config.setdefault("host_pool_gb", 40.0)
        self.config.setdefault("persistent_host_gb", 0.5)
        self.replay_tasks = set()
        self.closing = False
        self.event_file = (Path(self.out_path).parent / "events.jsonl").open("x", buffering=1)
        try:
            super().setup()
        except BaseException:
            self.teardown()
            raise

    async def _guarded(self, unit, coro):
        task = asyncio.current_task()
        self.replay_tasks.add(task)
        try:
            await super()._guarded(unit, coro)
        finally:
            self.replay_tasks.discard(task)

    def worker_command(self, command, env):
        arm = self.config["mode"]
        if self.mode in ("joined", "parked_read", "on_refusal") or arm == "observe-enabled":
            env["DJINN_PARKED_PROBE"] = "1"
        if arm == "parked-layered":
            env["DJINN_PROBE_LAYER_KV"] = "1"
        if not self.native:
            return command
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + ":" + env["PYTHONPATH"]
        return ["taskset", "-c", self.config.get("worker_cpus", "8-11"), sys.executable, "-B",
                "-m", "runners.native_retained", "--port", str(self.port), "--snapshot",
                self.header["models"]["llama3-8b"], "--policy", "recompute" if self.mode == "native-recompute" else "compact",
                "--kv-host-bytes", str(int(self.config["host_pool_gb"] * (1 << 30))),
                "--capture-host-bytes", str(int(self.config["persistent_host_gb"] * (1 << 30))),
                *(["--device-prefix-bytes", str(self.config["native_device_prefix_bytes"])]
                  if "native_device_prefix_bytes" in self.config else []),
                *(["--ready-read-priority"] if self.config.get("native_ready_read_priority") else []),
                *(["--layer-kv"] if self.mode == "native-layer" else [])]

    def worker_manifest(self, reply):
        if not self.native:
            return super().worker_manifest(reply)
        if reply != {"status": "success", "study": "native-retained-v1"}:
            raise RuntimeError(f"wrong native worker: {reply}")
        return reply

    def event(self, kind, unit, **fields):
        self.event_file.write(json.dumps(dict(event=kind, tenant=unit.tid, step=unit.index,
                                              at=self.clock(), **fields), separators=(",", ":"), default=str) + "\n")

    async def signal(self, unit, phase):
        request = {"session_id": unit.tid, "epoch": 1, "phase": phase}
        if phase == "IO_WAIT" and self.mode == "auto" and self.config.get("idle_placement") == "auto":
            request["kv_park"] = "auto"
        ticket = self.tickets.get(unit.tid)
        if ticket and phase == "COMPUTE":
            request["kv_ticket"] = ticket
        start = self.clock()
        kind, body = await asyncio.to_thread(raw_rpc, self.client_port, self._mt.SIGNAL_PHASE,
                                              self._ser.serialize_request(request), 120)
        if kind != self._mt.SIGNAL_PHASE:
            raise RuntimeError(f"unexpected phase reply {kind}")
        reply = self._ser.deserialize_response(body)
        self.event("phase", unit, phase=phase, start=start, request_ticket=ticket if phase == "COMPUTE" else None, reply=reply)
        self._phase_checked(unit.tid, phase, reply)
        success = reply.get("status") in ("ok", "success")
        if success and phase == "COMPUTE":
            self.tickets.pop(unit.tid, None)
        if phase == "IO_WAIT":
            current = parked_ticket(reply)
            if self.native and success:
                current = (reply.get("kv_placement") or {}).get("ticket")
            if current:
                self.tickets[unit.tid] = current
            else:
                self.tickets.pop(unit.tid, None)
        return reply

    async def exchange(self, model, inputs, meta):
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as wire
        from djinn.wire.owned_response import OwnedModelResponse
        payload = wire.serialize_execute_request(model, inputs, extra_metadata=meta)
        kind, body = await self.coord._send_tcp_request(self.coord._address_for(None), self._mt.EXECUTE_MODEL,
                                                        payload, execution_timeout=120)
        if kind != self._mt.EXECUTE_MODEL:
            raise RuntimeError(f"unexpected execute reply {kind}")
        if isinstance(body, OwnedModelResponse):
            return body.result, body.metrics, body.status, body.message
        return wire.deserialize_execute_response(body)

    async def _prefill_prefix(self, tid, model, prefix, *, prepare_capture=False):
        if not self.native:
            return await super()._prefill_prefix(tid, model, prefix, prepare_capture=prepare_capture)
        _, metrics, status, msg = await self.exchange(model, {"input_ids": torch.tensor([prefix])},
                    {"session_id": tid, "epoch": 1, "execution_phase": "prefill", "logits_reduction": "last_token"})
        if status != "success":
            raise Refusal(metrics.get("error_code"), msg)
        if metrics.get("kv_version") != 1:
            raise ValueError("native failed to confirm prefix v1")
        self.prefixed.add(tid)

    async def _step(self, unit):
        clean = unit.line["capture"] == "clean"
        attempts = 30 if clean else 1
        for index in range(attempts):
            try:
                await self.attempt(unit, clean)
                self._finish(unit, "ok", self.clock())
                return
            except Exception as exc:
                # Only documented pre-execution refusals can be retried.
                code = admission_code(getattr(exc, "code", None), str(exc))
                metadata = getattr(exc, "metrics", {}) or {}
                known_refusal = (isinstance(exc, Refusal) or (metadata.get("model_step") or {}).get("effect") == "not_committed"
                                 or bool(metadata.get("model_step_pre_admission")))
                self.event("failure", unit, code=code, detail=str(exc)[:400], attempt=index, known_refusal=known_refusal)
                if not known_refusal or code not in CLEAN_RETRY or index + 1 == attempts:
                    self._finish(unit, "refused" if code else "error", self.clock(), detail=str(exc)[:400])
                    return
                await asyncio.sleep(1)

    async def attempt(self, unit, clean):
        tid, line, ten = unit.tid, unit.line, unit.tenant
        if line["capture"] not in ("clean", "patch_clean") or not line["stateful_prefix_tokens"]:
            raise ValueError("the follow-up driver only accepts the frozen stateful C5 trace")
        model = ten["model"]
        vocab = self._vocab(model)
        ids = clamp_ids(unit_ids(ten, line, vocab), vocab)
        inputs = {"input_ids": torch.tensor([ids])}
        tail = self.phase_tail.pop(tid, None)
        if tail is not None:
            await tail
        ticket = self.tickets.get(tid)
        action_mode = self.mode if not clean and ticket and self.mode in ("joined", "parked_read") else None
        neutral = self.mode == "auto" and not clean
        should_park = False
        try:
            if tid not in self.prefixed:
                prefix = clamp_ids(context_ids(ten, vocab), vocab)
                if clean and self.mode == "auto":
                    await self._prefill_prefix(tid, model, prefix, prepare_capture=True)
                else:
                    await self._prefill_prefix(tid, model, prefix)
                should_park = True
            elif not action_mode and not neutral and not (
                    self.mode == "native-layer" and not clean and self.config.get("native_direct_reads")):
                should_park = True
                reply = await self.signal(unit, "COMPUTE")
                if self.mode != "observe" and reply.get("status") not in ("ok", "success"):
                    code = admission_code(reply.get("code") or reply.get("error_code"), reply.get("message"))
                    delay = wait_budget(unit.ready, self.clock()) if self.mode == "wait" and code in RETRYABLE_PHASE else 0
                    if delay:
                        self.event("bounded_wait", unit, delay=delay, original_ready=unit.ready)
                        await asyncio.sleep(delay)
                        reply = await self.signal(unit, "COMPUTE")
                    if reply.get("status") not in ("ok", "success"):
                        code = admission_code(reply.get("code") or reply.get("error_code"), reply.get("message"))
                        if self.mode == "on_refusal" and not clean and ticket and code == "RESOURCE_EXHAUSTED":
                            # No model launch took place. The worker verifies the ticket again.
                            action_mode = "parked_read"
                            self.event("read_after_refusal", unit, phase_code=code)
                        else:
                            raise Refusal(code, reply.get("message"))
            indices = patch_layers(line, MODELS[model]["layers"])
            positions = list(range(len(ids)))
            entries = []
            for layer in indices:
                name = f"{tid}-clean-{layer}"
                d = dict(module=f"model.layers.{layer}", state_id=name, session_id=tid, positions=positions,
                         expected_version=-1 if clean else self.versions.get((tid, name), 0))
                if clean:
                    d["return"] = False
                entries.append(d)
            meta = dict(session_id=tid, epoch=1, execution_phase="prefill", kv_probe=True, logits_reduction="last_token",
                        activation_directives={"capture" if clean else "patch": entries})
            if action_mode:
                meta["stage_options"] = {"parked_probe": {"mode": action_mode, "ticket": ticket}}
                # If the action has uncertain or partial progress, query placement again with IO_WAIT.
                should_park = True
            elif neutral:
                client = self.prefix_clients[tid]
                meta.update(session_prompt="delta", kv_read={"worker_epoch": client.worker_epoch, "version": client.version})
                should_park = True
            start = self.clock()
            value, metrics, status, msg = await self.exchange(model, inputs, meta)
            metrics = metrics or {}
            action = metrics.get("parked_probe") or {}
            if (action_mode or neutral) and action.get("ticket"):
                self.tickets[tid] = action["ticket"]
                should_park = False
            measured = {k: v for k, v in metrics.items() if k in ("activation_reads", "activation_captures", "parked_probe", "kv_version", "kv_read", "probe_kv_mode", "output_descriptor", "error_code")
                        or k.endswith(("_bytes", "_ms", "_latency"))}
            self.event("execute", unit, start=start, status=status, policy="auto" if neutral else action_mode or "ordinary", metrics=measured,
                       message=msg)
            if status != "success":
                code = metrics.get("error_code")
                if code in ("PROBE_REQUIRES_SESSION_KV", "SESSION_STATE_LOST"):
                    self.prefixed.discard(tid)
                    self.reprefills += 1
                raise Refusal(code, msg)
            if action_mode and (action.get("mode") != action_mode or not action.get("ticket")):
                raise ValueError("missing parked action completion receipt")
            if neutral and metrics.get("kv_read") != meta["kv_read"]:
                raise ValueError("neutral read returned a different KV version")
            receipts = metrics.get("activation_captures" if clean else "activation_reads") or []
            expected = {d["state_id"]: 0 if clean else d["expected_version"] for d in entries}
            used = {r["state_id"]: r.get("version") for r in receipts if r.get("session_id", tid) == tid}
            if len(receipts) != len(expected) or used != expected:
                raise ValueError(f"state receipt mismatch: {used} vs {expected}")
            if clean:
                self.versions.update({(tid, name): version for name, version in used.items()})
            self.event("visible", unit, **fingerprint(value, vocab))
        finally:
            if should_park and not getattr(self, "closing", False):
                self.phase_tail[tid] = asyncio.create_task(self.signal(unit, "IO_WAIT"))

    def teardown(self):
        if getattr(self, "loop", None) and self.loop.is_running():
            async def settle():
                self.closing = True
                pending = set(self.replay_tasks) | set(self.phase_tail.values())
                if pending:
                    _, rest = await asyncio.wait(pending, timeout=5)
                    for task in rest:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
            try:
                asyncio.run_coroutine_threadsafe(settle(), self.loop).result(9)
            except TimeoutError:
                pass
        super().teardown()
        if hasattr(self, "event_file"):
            self.event_file.close()


def main():
    from h2.open_arrivals import FixedArrivalRunner
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--duration", type=float, default=420)
    parser.add_argument("--fixed", action="store_true", help="release offers at their frozen wall-clock times")
    args = parser.parse_args()
    runner = FixedArrivalRunner if args.fixed else FollowupRunner
    config = dict(source=str(args.source.resolve()), mode=args.mode, duration_s=args.duration,
                  budget_bytes=24 << 30, host_pool_gb=40.0, persistent_host_gb=0.5,
                  probe=True, text_cap_gb=15.05, hbm_margin_gb=1.0, patch_mode="stored",
                  capture_return_max_bytes=256 << 20,
                  arrival_clock="fixed_per_tenant" if args.fixed else "closed")
    runner(args.trace.resolve(), args.out.resolve(), config).run()


if __name__ == "__main__":
    main()
