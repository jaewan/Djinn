"""Arm B: vLLM with automatic prefix caching, and B' with an external KV tier.

A session's turns are separate requests sharing a growing prefix; vLLM's APC
entry is its dormant-session equivalent. Preemption and recomputation are legal
and expected here -- disabling them would measure a system nobody runs.

vLLM has no interface to accept "I will be idle for ~15 s", so `go_idle` does
nothing. That is not an oversight in the adapter; it is the asymmetry the
experiment exists to measure, and it belongs in a named method rather than in a
footnote.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

from .arms import (ArmFailure, TurnOutcome, device_bytes_for, reconcile,
                   reduce_vllm_cached_tokens)
from .workload import Workload


class VllmArm:
    """Arm B when `connector` is None, arm B' when a KV connector is configured."""

    def __init__(self, *, connector: Optional[str] = None, engine=None,
                 gpu_memory_utilization: float = 0.90):
        self.name = "vllm_apc" if connector is None else f"vllm_kv_{connector}"
        self.connector = connector
        self.gpu_memory_utilization = gpu_memory_utilization
        self._engine = engine
        self._work: Optional[Workload] = None
        self._sessions = {}
        self._pids: List[int] = []

    def setup(self, work: Workload) -> None:
        self._work = work
        if self._engine is None:
            self._engine = _LiveVllm(self.connector, self.gpu_memory_utilization)
        self._pids = self._engine.start(work)

    def open_session(self, session: int) -> str:
        handle = f"dormancy-{session:04d}"
        self._sessions[handle] = {"prior_prefix": 0}
        return handle

    def turn(self, handle: str, turn: int, prompt_ids: List[int]) -> TurnOutcome:
        state = self._sessions.get(handle)
        if state is None:
            raise ArmFailure(f"turn on an unopened session {handle!r}")
        began = time.perf_counter()
        generated, cached_tokens, connector_hit = self._engine.generate(
            prompt_ids, self._work.generated_tokens)
        if len(generated) != self._work.generated_tokens:
            # Truncating to make the arms comparable would hide a real refusal.
            raise ArmFailure(
                f"engine generated {len(generated)} tokens, contract requires "
                f"{self._work.generated_tokens}")
        prior = state["prior_prefix"]
        engine_says = reduce_vllm_cached_tokens(cached_tokens, prior)
        reused = reconcile(engine_says, connector_hit) if prior else None
        state["prior_prefix"] = len(prompt_ids)
        return TurnOutcome(generated_ids=generated, reused_state=reused,
                           detail={"cached_tokens": cached_tokens,
                                   "prior_prefix": prior,
                                   "connector_hit": connector_hit,
                                   "seconds": time.perf_counter() - began})

    def turn_batch(self, requests):
        """Serve several due turns in ONE engine call.

        Continuous batching is this engine's central strength. Driving it one
        request at a time would measure a crippled vLLM and hand Djinn a margin
        it did not earn, so the arm takes the whole batch and lets the scheduler
        do what it is good at.
        """
        if not requests:
            return []
        for handle, _turn, _ids in requests:
            if handle not in self._sessions:
                raise ArmFailure(f"turn on an unopened session {handle!r}")
        began = time.perf_counter()
        replies = self._engine.generate_batch(
            [list(ids) for _h, _t, ids in requests], self._work.generated_tokens)
        if len(replies) != len(requests):
            raise ArmFailure(f"engine returned {len(replies)} replies for {len(requests)} prompts")
        elapsed = time.perf_counter() - began
        outcomes = []
        for (handle, turn, ids), (generated, cached, connector_hit) in zip(requests, replies):
            if len(generated) != self._work.generated_tokens:
                raise ArmFailure(
                    f"engine generated {len(generated)} tokens, contract requires "
                    f"{self._work.generated_tokens}")
            prior = self._sessions[handle]["prior_prefix"]
            engine_says = reduce_vllm_cached_tokens(cached, prior)
            reused = reconcile(engine_says, connector_hit) if prior else None
            self._sessions[handle]["prior_prefix"] = len(ids)
            outcomes.append(TurnOutcome(
                generated_ids=list(generated), reused_state=reused,
                detail={"cached_tokens": cached, "prior_prefix": prior,
                        "connector_hit": connector_hit, "batch": len(requests),
                        "seconds": elapsed}))
        return outcomes

    def go_idle(self, handle: str, expected_seconds: float) -> None:
        """Nothing to do: vLLM has no interface for a declared idle period."""

    def wake(self, handle: str) -> None:
        """Nothing to do: the next request faults the prefix back, or recomputes it."""

    def idle_gpu_bytes(self) -> Optional[int]:
        return device_bytes_for(self._pids)

    def teardown(self) -> dict:
        return self._engine.stop() if self._engine else {}


class _LiveVllm:
    """The real engine. Separated so the arm's reductions are testable without a GPU."""

    def __init__(self, connector: Optional[str], gpu_memory_utilization: float):
        self.connector = connector
        self.gpu_memory_utilization = gpu_memory_utilization
        self._llm = None
        self._params = None

    def start(self, work: Workload) -> List[int]:
        from vllm import LLM, SamplingParams

        kwargs = dict(model=work.model, revision=work.revision, dtype=work.dtype,
                      enable_prefix_caching=True,
                      gpu_memory_utilization=self.gpu_memory_utilization)
        if self.connector:
            # B': the external KV tier. Recorded verbatim in the cell notes so a
            # reader knows which incumbent was actually measured.
            kwargs["kv_transfer_config"] = self.connector
        self._llm = LLM(**kwargs)
        self._params = SamplingParams(max_tokens=work.generated_tokens, temperature=0.0)
        return [os.getpid()]

    def generate(self, prompt_ids, generated_tokens):
        return self.generate_batch([list(prompt_ids)], generated_tokens)[0]

    def generate_batch(self, prompts, generated_tokens):
        from vllm import TokensPrompt

        outputs = self._llm.generate(
            [TokensPrompt(prompt_token_ids=list(ids)) for ids in prompts],
            self._params, use_tqdm=False)
        if len(outputs) != len(prompts):
            raise ArmFailure(f"engine returned {len(outputs)} outputs for {len(prompts)} prompts")
        return [(list(o.outputs[0].token_ids), getattr(o, "num_cached_tokens", None), None)
                for o in outputs]

    def stop(self) -> dict:
        notes = {"connector": self.connector,
                 "gpu_memory_utilization": self.gpu_memory_utilization}
        self._llm = None
        return notes
