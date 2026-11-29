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

from .arms import (ArmFailure, TurnOutcome, check_host_tier, device_bytes_for, reconcile,
                   with_descendants,
                   reduce_vllm_cached_tokens)
from .workload import Workload


# Connector short name -> the class name vLLM's factory registers.
_CONNECTORS = {"lmcache": "LMCacheConnectorV1",
               "lmcache_mp": "LMCacheMPConnector",
               "offloading": "OffloadingConnector"}


class VllmArm:
    """Arm B when `connector` is None, arm B' when a KV connector is configured."""

    def __init__(self, *, connector: Optional[str] = None, engine=None,
                 gpu_memory_utilization: float = 0.90,
                 host_tier_gb: Optional[float] = None):
        self.name = "vllm_apc" if connector is None else f"vllm_kv_{connector}"
        self.connector = connector
        self.gpu_memory_utilization = gpu_memory_utilization
        # B' exists to remove the difference that would otherwise explain any
        # result: Djinn is given a declared host swap pool and vLLM, as B, has
        # no host tier at all. Comparing them decides whether having somewhere
        # to spill helps, not whether decoupling a session's lifetime helps.
        # B' gives vLLM a host tier of the SAME declared size, so what remains
        # between the arms is the policy, not the memory.
        self.host_tier_gb = host_tier_gb
        self._engine = engine
        self._work: Optional[Workload] = None
        self._sessions = {}
        self._pids: List[int] = []
        self._block_size = 16          # replaced by what the engine resolves

    def setup(self, work: Workload) -> None:
        self._work = work
        if self._engine is None:
            self._engine = _LiveVllm(self.connector, self.gpu_memory_utilization,
                                     host_tier_gb=self.host_tier_gb)
        self._pids = self._engine.start(work)
        resolved = getattr(self._engine, "_resolved", None) or {}
        self._block_size = int(resolved.get("block_size") or 16)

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
        engine_says = reduce_vllm_cached_tokens(cached_tokens, prior, self._block_size)
        reused = reconcile(engine_says, connector_hit) if prior else None
        state["prior_prefix"] = len(prompt_ids)
        return TurnOutcome(generated_ids=generated, reused_state=reused,
                           detail={"cached_tokens": cached_tokens,
                                   "prior_prefix": prior,
                                   "block_size": self._block_size,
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
            engine_says = reduce_vllm_cached_tokens(cached, prior, self._block_size)
            reused = reconcile(engine_says, connector_hit) if prior else None
            self._sessions[handle]["prior_prefix"] = len(ids)
            outcomes.append(TurnOutcome(
                generated_ids=list(generated), reused_state=reused,
                detail={"cached_tokens": cached, "prior_prefix": prior,
                        "block_size": self._block_size,
                        "connector_hit": connector_hit, "batch": len(requests),
                        "seconds": elapsed}))
        return outcomes

    def go_idle(self, handle: str, expected_seconds: float) -> None:
        """Nothing to do: vLLM has no interface for a declared idle period."""

    def wake(self, handle: str) -> None:
        """Nothing to do: the next request faults the prefix back, or recomputes it."""

    def idle_gpu_bytes(self) -> Optional[int]:
        # vLLM V1 owns the device from its EngineCore CHILD, not from this
        # process. Asking about self alone reported 0 bytes for an arm holding
        # roughly 40 GB -- the same false zero the Djinn arm had, and just as
        # material here, since device residency while idle is half of what this
        # experiment compares.
        return device_bytes_for(with_descendants(self._pids))

    def teardown(self) -> dict:
        return self._engine.stop() if self._engine else {}


class _LiveVllm:
    """The real engine. Separated so the arm's reductions are testable without a GPU."""

    def __init__(self, connector: Optional[str], gpu_memory_utilization: float,
                 host_tier_gb: Optional[float] = None):
        self.connector = connector
        self.host_tier_gb = host_tier_gb
        self.gpu_memory_utilization = gpu_memory_utilization
        self._llm = None
        self._params = None
        self._resolved = None

    def start(self, work: Workload) -> List[int]:
        import os

        # Skip flashinfer's JIT sampler. This workload is GREEDY -- temperature 0
        # and top_p 1 -- so no top-k/top-p sampling happens at all and the
        # flashinfer kernel is never on the path that produces a token: turning
        # it off cannot change a single output. What it does avoid is building
        # it. flashinfer compiles the kernel at engine start with whatever c++
        # is on PATH, here conda's GCC 14.3, and the result then fails to load
        # against the system libstdc++ it is newer than. The attention path is
        # untouched -- vLLM still uses flash attention, which is what decides
        # the KV capacity this experiment measures.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        self._declare_host_tier()

        from vllm import LLM, SamplingParams

        # Engine and sampling settings follow the campaign's existing incumbent
        # configuration (resubmission_fleet/r9s_incumbent.py) rather than being
        # invented here. Two of them decide whether cells even complete:
        #
        #   ignore_eos=True  -- without it generation stops at EOS and the arm
        #     returns fewer tokens than the contract requires, which this adapter
        #     correctly refuses. Every cell would have failed on synthetic text.
        #   max_model_len    -- the prompt grows each turn, so the engine must be
        #     told the largest context a session will reach or it rejects the
        #     later turns rather than the first.
        longest = work.prompt_tokens + work.turns * (work.generated_tokens + work.suffix_tokens)
        kwargs = dict(model=work.model, revision=work.revision, tokenizer_revision=work.revision,
                      dtype=work.dtype, max_model_len=longest,
                      gpu_memory_utilization=self.gpu_memory_utilization,
                      block_size=16, enforce_eager=False, enable_prefix_caching=True,
                      disable_log_stats=False, cpu_offload_gb=0)
        if self.connector:
            kwargs["kv_transfer_config"] = self._kv_transfer_config()
        self._llm = LLM(**kwargs)

        # Verify what the engine RESOLVED, not what was asked for. A silently
        # downgraded dtype or a prefix cache that did not turn on would make the
        # comparison meaningless while every number still looked plausible.
        resolved = self._llm.llm_engine.vllm_config
        dtype = str(self._llm.llm_engine.model_config.dtype).removeprefix("torch.")
        if dtype != work.dtype:
            raise ArmFailure(f"engine resolved dtype {dtype}, plan requires {work.dtype}")
        if not resolved.cache_config.enable_prefix_caching:
            raise ArmFailure("engine did not enable prefix caching; there is no dormant-session "
                             "equivalent to measure")
        wanted = _CONNECTORS.get(self.connector) if self.connector else None
        got = (resolved.kv_transfer_config.kv_connector
               if resolved.kv_transfer_config else None)
        if got != wanted:
            raise ArmFailure(f"engine resolved kv connector {got!r}, expected {wanted!r}")
        host_tier = self._verify_host_tier()
        self._resolved = dict(dtype=dtype, kv_connector=got,
                              block_size=resolved.cache_config.block_size,
                              host_tier_gb=host_tier,
                              max_model_len=resolved.model_config.max_model_len,
                              max_num_seqs=resolved.scheduler_config.max_num_seqs,
                              kv_cache_dtype=resolved.cache_config.cache_dtype)

        self._params = SamplingParams(temperature=0, max_tokens=work.generated_tokens,
                                      ignore_eos=True, repetition_penalty=1, top_p=1,
                                      detokenize=False)
        return [os.getpid()]

    def _kv_transfer_config(self):
        """The connector, as a real config object rather than its name.

        Passing the bare string through as kv_transfer_config was a stub: vLLM
        wants a KVTransferConfig, so B' could never have started.
        """
        from vllm.config import KVTransferConfig

        name = _CONNECTORS.get(self.connector)
        if name is None:
            raise ArmFailure(
                f"unknown kv connector {self.connector!r}; known: {sorted(_CONNECTORS)}")
        return KVTransferConfig(kv_connector=name, kv_role="kv_both")

    def _declare_host_tier(self) -> None:
        """Tell LMCache how much host memory it may use, before the engine starts.

        Djinn declares --host-swap-pool-gb. This is the same declaration for the
        baseline, and it has to be made before the engine comes up because
        LMCache reads its configuration at import.
        """
        import os

        if self.connector != "lmcache" or self.host_tier_gb is None:
            return
        check_host_tier(self.host_tier_gb, what="LMCache host tier")
        os.environ["LMCACHE_LOCAL_CPU"] = "True"
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = str(float(self.host_tier_gb))

    def _verify_host_tier(self) -> Optional[float]:
        """What LMCache RESOLVED, not what we asked for.

        A tier that silently fell back to its 5 GB default would make B' look
        like a fair control while giving the baseline a twentieth of the host
        memory Djinn was given -- and every number would still look plausible.
        """
        if self.connector != "lmcache":
            return None
        try:
            from lmcache.v1.config import LMCacheEngineConfig
            config = LMCacheEngineConfig.from_env()
            resolved = float(getattr(config, "max_local_cpu_size", 0.0))
            if not getattr(config, "local_cpu", False):
                raise ArmFailure("LMCache resolved local_cpu disabled; B' would have no host tier")
        except ImportError as exc:
            raise ArmFailure(f"lmcache is not importable in this venv: {exc!r}")
        if self.host_tier_gb is not None and abs(resolved - float(self.host_tier_gb)) > 1e-6:
            raise ArmFailure(
                f"LMCache resolved a {resolved} GB host tier, plan declared "
                f"{self.host_tier_gb} GB; the arms would not be comparable")
        return resolved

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
                 "host_tier_gb": self.host_tier_gb,
                 "gpu_memory_utilization": self.gpu_memory_utilization,
                 "flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
                 "resolved": getattr(self, "_resolved", None)}
        self._llm = None
        return notes
