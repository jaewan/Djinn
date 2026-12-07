"""
Hybrid Executor: Unified execution with lazy output references

Implements the v2.3 architecture feature: "Hybrid Executor with Lazy Output"
"""
from __future__ import annotations

"""

Execution Flow:
┌─────────────────────────────────────┐
│ 1. Memory Plan                      │ ← From MetaSimulator
│    (allocations, watermark)         │
└─────────────────────────────────────┘
            ↓
┌─────────────────────────────────────┐
│ 2. Allocate tensors (VMU)          │
│    Persistent: KV cache             │
│    Volatile: Activations            │
└─────────────────────────────────────┘
            ↓
┌─────────────────────────────────────┐
│ 3. Execute Graph                    │
│    Operations on slab views         │
│    Stream 1: DMA (H2D/D2H)          │
│    Stream 2: Compute (GPU)          │
└─────────────────────────────────────┘
            ↓
┌─────────────────────────────────────┐
│ 4. Return RemoteRefs                │ ← Lazy output
│    Not concrete tensors             │
│    Only IDs + shapes (bytes)        │
└─────────────────────────────────────┘
            ↓
┌─────────────────────────────────────┐
│ 5. Cleanup                          │
│    Reset volatile memory            │
│    Keep persistent (KV)             │
└─────────────────────────────────────┘

Key Innovations:
1. Slab-based execution: All tensors in single buffer
2. Lazy outputs: RemoteRef instead of data transfer
3. Watermark reset: Efficient volatile memory reuse
4. Two CUDA streams: Overlap network and compute
"""

import logging
import contextlib
import asyncio
import torch
import os
import sys
import torch.nn as nn
from typing import Dict, Any, List, Optional, Tuple, Union
import time
from dataclasses import dataclass, field
from enum import Enum

from .optimizations.phase_executor import PhaseAwareExecutor, ExecutionPhase
from .meta_simulator import MemoryEstimationError

logger = logging.getLogger(__name__)


def eos_position_from_sequence(generated: "torch.Tensor", eos_ids: List[int]) -> Optional[int]:
    """First index in `generated` holding an EOS id, or None.

    Computed once from the finished sequence rather than per token. The
    observation-only path must not add a Python branch on a CUDA tensor inside
    the decode loop: `if (hit & unfinished).any()` forces a device
    synchronisation every step, which is a real cost even though the emitted
    token count is unchanged. Preserving output length is not preserving
    performance.

    Index convention: position within the GENERATED tokens, 0-based. If
    `generated_ids[k]` is EOS then this returns k; it is not an index into the
    full transcript.
    """
    if not eos_ids or generated is None or generated.numel() == 0:
        return None
    flat = generated.reshape(-1)
    hit = torch.zeros_like(flat, dtype=torch.bool)
    for e in eos_ids:
        hit |= flat == e
    idx = torch.nonzero(hit, as_tuple=False)
    return int(idx[0].item()) if idx.numel() else None


def _resolve_eos_ids(model, generation_params: Optional[Dict[str, Any]] = None) -> List[int]:
    """EOS token ids for this model, most explicit source first.

    Returns a list because modern instruction models declare several: Llama-3
    ships both <|end_of_text|> and <|eot_id|>, and stopping on only one of them
    runs past the end of a turn. An empty list means "no EOS is known", in which
    case the caller must not claim a generation finished.

    Order: the request's own generation params, then generation_config (which is
    what .generate() consults), then the model config. Never guessed.
    """
    raw = None
    if generation_params and generation_params.get('eos_token_id') is not None:
        raw = generation_params['eos_token_id']
    else:
        for holder in (getattr(model, 'generation_config', None),
                       getattr(model, 'config', None)):
            candidate = getattr(holder, 'eos_token_id', None) if holder else None
            if candidate is not None:
                raw = candidate
                break
    if raw is None:
        return []
    ids = raw if isinstance(raw, (list, tuple, set)) else [raw]
    return [int(i) for i in ids if i is not None]


async def _poll_completion(event, loop, *, budget_s=0.02):
    """Wait for a short, known-duration GPU tail without a thread hop.

    Yields to the loop between queries, so other requests keep being read and
    decoded. Past the budget, falls back to a blocking wait off the loop. A
    cancellation joins the event first: the caller's guard must not be
    released while the device is still executing this request.
    """
    deadline = time.monotonic() + budget_s
    try:
        while not event.query():
            if time.monotonic() > deadline:
                await loop.run_in_executor(None, event.synchronize)
                return
            await asyncio.sleep(0)
    except BaseException:
        event.synchronize()
        raise


@torch.no_grad()
def run_generation_loop(model, gpu_inputs: Dict[str, Any],
                        generation_params: Dict[str, Any]) -> Dict[str, Any]:
    """Token-by-token decode with KV capture. THE production generation path.

    Extracted from `execute_with_lazy_outputs` so tests can drive the real logic
    instead of a copy: a mirrored loop in a test proves only that the copy works.

    A forward loop is used rather than `model.generate()` because the KV cache
    must be captured for the session scheduler.

    Cache/pending boundary -- the reason this returns more than tokens. Each
    step feeds y_k back as the next input, so after G steps the returned KV
    covers `caller_input + y_1..y_{G-1}`: the final sampled token has been
    produced but never attended over. It is therefore CLIENT-OWNED and must head
    the next request's suffix. Resending only new tokens loses it; resending all
    generated tokens duplicates y_1..y_{G-1}. Verified on TinyLlama: prompt=7,
    G=3 -> returned KV covers 9.

    `@torch.no_grad()` is on the function rather than left to the caller. The
    production path already wraps this in `with activation_session,
    torch.no_grad():` and nesting is harmless, but this is now a module-level
    function that tests, benchmarks and future callers invoke directly, and
    calling it without no_grad silently builds autograd graphs. Measured cost of
    that mistake on TinyLlama at G=128: 19.49 ms/token against 14.40, +35% plus
    the activation memory. It fooled this author's own first benchmark.

    EOS: stopping is opt-in (`stop_on_eos`, default off) because it changes how
    many tokens a request emits, and prior throughput numbers were measured
    against a loop that always ran to `max_new_tokens`. Observation is
    unconditional but happens once, after the loop -- a per-token Python branch
    on a CUDA tensor would synchronise every step.
    """
    max_new_tokens = generation_params.get('max_new_tokens', 50)
    do_sample = generation_params.get('do_sample', False)
    temperature = generation_params.get('temperature', 1.0)
    top_p = generation_params.get('top_p', 1.0)
    top_k = generation_params.get('top_k', 0)
    num_beams = generation_params.get('num_beams', 1)
    # Both keys survive the client/server allowlists. Ignoring a non-default
    # value would silently run a different algorithm. Keep the qualified greedy
    # and temperature/top-k paths; nucleus and beam search need their own loop.
    if isinstance(top_p, bool) or top_p != 1.0:
        raise ValueError("GENERATION_OPTION_UNSUPPORTED: only top_p=1.0 is supported")
    if isinstance(num_beams, bool) or not isinstance(num_beams, int) or num_beams != 1:
        raise ValueError("GENERATION_OPTION_UNSUPPORTED: only num_beams=1 is supported")

    input_ids = gpu_inputs.get('input_ids')
    past_key_values = gpu_inputs.get('past_key_values', None)
    if input_ids is None:
        raise ValueError("input_ids required for generation")
    if (not torch.is_tensor(input_ids) or input_ids.ndim != 2
            or input_ids.shape[0] != 1 or input_ids.shape[1] == 0):
        raise ValueError(
            "GENERATION_INPUT_UNSUPPORTED: input_ids must be one nonempty "
            "unpadded sequence with shape [1, tokens]")
    # This loop relies on each supported model deriving positions from cache
    # length. Silently dropping explicit masks/positions can produce plausible
    # but incorrect continuations, including for a padded batch of size one.
    # Supporting padded generation needs mask growth and cache/position rules;
    # fail closed instead of advertising that unimplemented contract. Ordinary
    # forward calls still pass their inputs through unchanged.
    for key in ('attention_mask', 'position_ids', 'cache_position'):
        if gpu_inputs.get(key) is not None:
            raise ValueError(
                f"GENERATION_INPUT_UNSUPPORTED: {key} is not supported by the "
                "unpadded single-sequence generation loop; use ordinary "
                "forward execution for explicit mask/position control")
    if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError(
            f"max_new_tokens must be a positive int, got {max_new_tokens!r}")

    eos_ids = _resolve_eos_ids(model, generation_params)
    stop_on_eos = bool(generation_params.get('stop_on_eos', False))
    if stop_on_eos and not eos_ids:
        raise ValueError(
            "stop_on_eos was requested but no EOS id is configured for this "
            "model and none was supplied; refusing to claim a generation "
            "finished on an unknown token")
    pad_id = generation_params.get('pad_token_id')
    stop_reason = 'max_new_tokens'
    unfinished = torch.ones(input_ids.shape[0], dtype=torch.bool,
                            device=input_ids.device)

    # Cooperative revocation. Without it a request's total deadline means
    # nothing for the case that motivated it: a 70B generation blocks its thread
    # for the whole run (the H1 incident measured 648.5 s), so no timer fires and
    # no cancellation is delivered until it finishes on its own. Checking here
    # makes the enforcement granularity one decode step instead of one request.
    #
    # The docstring above rejects per-token Python branches on CUDA tensors
    # because they synchronise every step. That objection does not apply to this
    # one: the callable inspects a monotonic clock and a flag, never device
    # state, so it costs no sync. `stop_on_eos` already establishes that a
    # conditional break is acceptable when it must decide to stop.
    revocation_check = generation_params.get('_revocation_check')
    reuse_request_kv = os.environ.get('DJINN_REQUEST_KV_REUSE', '0') == '1'
    private_request_cache = None

    generated_ids = []
    model_output = None
    for _step in range(max_new_tokens):
        if revocation_check is not None:
            revoked = revocation_check()
            if revoked:
                # Stop issuing new work. Already-issued work is not abandoned:
                # the caller still joins its terminal fence, because no CUDA
                # kernel can be cancelled once launched.
                stop_reason = str(revoked)
                break
        if _step == 0 and reuse_request_kv:
            from .request_kv_reuse import prepare_request_kv
            prepared = prepare_request_kv(model, past_key_values,
                input_ids.shape[-1], max_new_tokens, stop_on_eos=stop_on_eos)
            if prepared is not past_key_values:
                private_request_cache = prepared
                past_key_values = prepared
        model_output = model(input_ids=input_ids, past_key_values=past_key_values,
                             use_cache=True, return_dict=True)
        logits = model_output.logits[:, -1:, :]
        past_key_values = model_output.past_key_values

        if do_sample:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            if top_k > 0:
                top_k_probs, top_k_ids = torch.topk(probs, top_k)
                probs = torch.zeros_like(probs).scatter(-1, top_k_ids, top_k_probs)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(probs.squeeze(-2), num_samples=1)
        else:
            next_token = logits.argmax(dim=-1)

        # Only the stopping path may branch per token: it must decide to break.
        if stop_on_eos:
            if pad_id is not None:
                next_token = torch.where(
                    unfinished.unsqueeze(-1), next_token,
                    torch.full_like(next_token, int(pad_id)))
            hit = torch.zeros_like(unfinished)
            for e in eos_ids:
                hit |= (next_token == e).any(dim=-1)
            unfinished = unfinished & ~hit

        generated_ids.append(next_token)
        input_ids = next_token

        # The EOS token itself is kept, matching generate().
        if stop_on_eos and not unfinished.any():
            stop_reason = 'eos'
            break

    if generated_ids:
        generated_tokens = torch.cat(generated_ids, dim=-1)
    else:
        generated_tokens = torch.tensor([], dtype=torch.long,
                                        device=getattr(model, 'device', 'cpu'))

    eos_position = eos_position_from_sequence(generated_tokens, eos_ids)
    if eos_position is not None and stop_reason != 'eos':
        logger.info(
            "Generation emitted EOS at generated index %d but continued to %d "
            "tokens: stop_on_eos is off, so requested tokens are not completed "
            "work here.", eos_position, generated_tokens.shape[-1])

    n_gen = int(generated_tokens.shape[-1]) if generated_tokens.numel() else 0
    if private_request_cache is not None and past_key_values is private_request_cache:
        from .request_kv_reuse import finish_request_kv
        past_key_values = finish_request_kv(private_request_cache)
    return {
        'generated_ids': generated_tokens,
        'past_key_values': past_key_values,
        'logits': model_output.logits if model_output is not None else None,
        'requested_new_tokens': max_new_tokens,
        'generated_token_count': n_gen,
        'stop_reason': stop_reason,
        'eos_position': eos_position,
        'eos_index_convention': 'index into generated_ids, 0-based',
        'stop_on_eos': stop_on_eos,
        'eos_token_ids': list(eos_ids),
        'pending_suffix': generated_tokens[..., -1:] if n_gen else generated_tokens,
        'cached_generated_tokens': max(n_gen - 1, 0),
    }


def _begin_cuda_allocator_window(device: int = 0) -> Optional[int]:
    """Start best-effort per-request allocator telemetry.

    The production server holds its process-wide GPU execution guard around
    this call.  Telemetry must never change request success semantics, so an
    unavailable or failing CUDA metrics API disables the sample instead.
    """
    if not torch.cuda.is_available():
        return None
    try:
        from .cuda_memory_snapshot import allocator_counters
        baseline = allocator_counters(device).allocated
        torch.cuda.reset_peak_memory_stats(device)
        return baseline
    except Exception as exc:
        logger.debug("CUDA allocator telemetry unavailable: %s", exc)
        return None


def _end_cuda_allocator_window_mb(
    baseline_bytes: Optional[int], device: int = 0
) -> Optional[float]:
    """Return peak MiB above the baseline, or None if telemetry is unavailable."""
    if baseline_bytes is None:
        return None
    try:
        from .cuda_memory_snapshot import allocator_counters
        peak_bytes = allocator_counters(device).peak_allocated
    except Exception as exc:
        logger.debug("CUDA allocator peak telemetry unavailable: %s", exc)
        return None
    return max(0, peak_bytes - baseline_bytes) / 1024**2


@dataclass
class ExecutionMetrics:
    """Metrics from execution."""
    duration_ms: float
    memory_peak_mb: float
    memory_persistent_mb: float
    memory_volatile_mb: float
    activations_count: int
    output_refs_count: int
    success: bool
    plan_summary: Optional[Dict[str, Any]] = None
    timing_breakdown: Dict[str, float] = field(default_factory=dict)
    # What djinn.capture_activation stored during this pass, so the client can
    # build a handle for state whose shape only the worker knew.
    activation_captures: Optional[List[Dict[str, Any]]] = None
    # D6a: returned capture values (CPU tensors) and why they were omitted, if so.
    activation_values: Optional[Dict[str, Any]] = None
    activation_values_omitted: Optional[str] = None
    continuation: Optional[Dict[str, Any]] = None
    activation_reads: Optional[List[Dict[str, Any]]] = None


class StageType(Enum):
    ENCODER = "encoder"
    DECODER = "decoder"


@dataclass
class StageExecutionResult:
    """Result wrapper for partial stage execution."""

    stage: StageType
    state_handle: Optional['StageHandle'] = None  # Forward reference to avoid circular import
    outputs: Optional[Any] = None


EXACTNESS_TIERS = ('bitwise', 'observation', 'tolerance')


def request_tier(request) -> str:
    """The request's exactness tier; 'observation' when the client named none."""
    tier = request.get('_exactness') if isinstance(request, dict) else None
    return tier or 'observation'


def last_position_head_enabled(request=None) -> bool:
    """On by default (user decision, 1 Dec 2026): last-token requests compute one logit row.

    Contract: a last-token response is the output head applied to the last
    position's final hidden state. It is deterministic for a given request,
    but not bit-identical to slicing a full-sequence head output (a one-row
    matmul may differ in the last bits). DJINN_LAST_POSITION_HEAD=0 restores
    the slicing behaviour for every request; a bitwise-tier request
    (djinn.exactness('bitwise')) gets it for that request."""
    if request is not None and request_tier(request) == 'bitwise':
        return False
    return os.environ.get('DJINN_LAST_POSITION_HEAD', '1') == '1'


def _last_position_head(model, inputs, compact_last_logits, directives):
    head, length = _last_position_head_target(model, inputs, compact_last_logits, directives)
    return (head.register_forward_pre_hook(_slice_head_input), length) if head is not None else (None, None)


_DIRECT_OUTPUT_HEADS = {
    ('transformers.models.gpt2.modeling_gpt2', 'GPT2LMHeadModel'),
    ('transformers.models.llama.modeling_llama', 'LlamaForCausalLM'),
    ('transformers.models.opt.modeling_opt', 'OPTForCausalLM'),
}


@dataclass(frozen=True, slots=True)
class OutputHeadPlan:
    """The response slice, projection, and workspace discount for one request."""
    compact: bool
    projected_length: Optional[int]
    one_row_workspace: bool

    @classmethod
    def for_request(cls, model, inputs, request, *, compact):
        head, length = _last_position_head_target(
            model, inputs, compact, inputs.get('_activation_directives'), request=request)
        if head is None:
            return cls(compact, None, False)
        # A custom forward may use the weights directly, bypassing the module
        # hook. It can still try the optimization under a full-head reservation.
        model_type = type(model)
        direct = ((model_type.__module__, model_type.__name__) in _DIRECT_OUTPUT_HEADS
                  and getattr(sys.modules.get('transformers'), '__version__', None) == '4.44.2'
                  and getattr(sys.modules.get(model_type.__module__), model_type.__name__, None) is model_type
                  and 'forward' not in vars(model)
                  and type(head) is torch.nn.Linear and 'forward' not in vars(head))
        return cls(compact, length, direct)


def _last_position_head_target(model, inputs, compact_last_logits, directives, *, request=None):
    """Resolve the candidate head for admission or launch.

    Only for a plain forward whose caller asked for last-token logits, a batch
    of one sequence longer than one token, a model with an ``lm_head`` module,
    and no activation directive on the head itself. Returns (head or None,
    original sequence length or None). The kept row is computed from the same
    final hidden state; the head's matmul runs with one row instead of L, so
    the value may differ from the full computation in the last bits.
    """
    if not compact_last_logits or not last_position_head_enabled(request) or not isinstance(inputs, dict):
        return None, None
    if (inputs.get('_continuation') is not None
            or (inputs.get('_generation_params') and hasattr(model, 'generate'))
            or getattr(getattr(model, 'config', None), 'pretraining_tp', 1) != 1
            or (directives is not None and not isinstance(directives, dict))):
        return None, None
    head = getattr(model, 'lm_head', None)
    ids = inputs.get('input_ids')
    if (not isinstance(head, torch.nn.Module) or not torch.is_tensor(ids) or ids.dim() != 2
            or ids.shape[0] != 1 or ids.shape[1] <= 1):
        return None, None
    if directives:
        for group in ('capture', 'patch'):
            entries = directives.get(group, ())
            if not isinstance(entries, (list, tuple)):
                return None, None
            if any(isinstance(d, dict) and str(d.get('module')).split('.', 1)[0] == 'lm_head'
                   for d in entries):
                return None, None

    return head, int(ids.shape[1])


def _slice_head_input(_module, args):
    hidden = args[0]
    if torch.is_tensor(hidden) and hidden.dim() == 3 and hidden.shape[1] > 1:
        return (hidden[:, -1:, :],) + tuple(args[1:])
    return None


class HybridExecutor:
    """
    Unified executor for graph and model cache execution.
    
    Handles:
    - Slab-based memory allocation
    - Watermark-aware execution
    - Lazy output references
    - Volatile memory reset
    - Two-stream pipelined execution
    """
    
    def __init__(self, vmu, meta_simulator=None):
        """
        Initialize hybrid executor.
        
        Args:
            vmu: Unified VMU instance
            meta_simulator: MetaSimulator for planning
        """
        self.vmu = vmu
        self.meta_simulator = meta_simulator
        self.stream_compute = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.stream_transfer = torch.cuda.Stream() if torch.cuda.is_available() else None
        # Restored KV is allocated on the pool's restore stream and consumed
        # here: register so the pool marks it as used by this stream (I5).
        from . import compute_streams
        compute_streams.register(self.stream_compute)
        
        total_gpu_mb = 24000
        if torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(0)
                total_gpu_mb = props.total_memory / (1024 * 1024)
            except Exception:
                pass
        self.phase_executor = PhaseAwareExecutor(
            total_gpu_memory_mb=total_gpu_mb,
            enable_profiling=False
        )
        
        logger.info("✅ HybridExecutor initialized")
    
    async def execute_with_lazy_outputs(self,
                                        model: nn.Module,
                                        inputs: Dict[str, torch.Tensor],
                                        session_id: Optional[str] = None,
                                        return_lazy: bool = True,
                                        execution_phase: Optional[str] = None,
                                        compact_last_logits: bool = False,
                                        compact_choice_ids: Optional[List[int]] = None,
                                        opening_timeline_path: Optional[str] = None,
                                        opening_handoff: bool = False,
                                        opening_handoff_deadline: Optional[float] = None,
                                        borrowed_read: bool = False,
                                        preserve_patch_placement: bool = False,
                                        graph_replay: bool = False,
                                        last_position_head: bool = True,
                                        *, graph_placement=None,
                                        output_head_plan: Optional[OutputHeadPlan] = None) -> Union[torch.Tensor, List]:
        """
        Execute model with lazy output references and stream locking.
        
        Strategy:
        1. Acquire stream lock (one execution at a time)
        2. Plan memory allocation
        3. Execute forward pass
        4. Skeletonize outputs (preserve structure, use RemoteRefStubs)
        5. Reset volatile memory
        6. Release stream lock
        
        Args:
            model: Model to execute
            inputs: Input tensors
            session_id: Session ID for GC registration
            return_lazy: Whether to return RemoteRefs (True) or concrete tensors (False)
        
        Returns:
            RemoteRefs (or skeletonized structure) if return_lazy=True, else concrete tensors
        """
        from .completion_safe_launch import (
            GpuCompletionUnknown, offloop_launch_requested, run_completion_safe)
        if output_head_plan is not None:
            compact_last_logits = output_head_plan.compact
        offloop_launch = offloop_launch_requested(model, inputs, return_lazy=return_lazy)
        completion_joined = False
        trace_admission = os.environ.get("DJINN_STEP_ADMISSION_TRACE") == "1"
        device_complete_at = None
        start_time = time.perf_counter()
        timing_breakdown = {}
        # The server serializes this region with its process-wide GPU guard.
        # Measure the real CUDA allocator high-water; the VMU stack offset stays
        # zero for ordinary Hugging Face forwards and is not activation memory.
        allocator_baseline_bytes = _begin_cuda_allocator_window()
        continuation_result = None
        continuation_executor = None
        event = None
        event_recorded = False
        exec_stream = None
        compact_host_lease = None
        compact_original_length = None
        choice_device_scores = None
        choice_scores_gathered = False
        logits_d2h_bytes = None
        
        try:
            phase_enum = self._resolve_phase(execution_phase, inputs)
            phase_label = phase_enum.value if phase_enum else "unknown"
            logger.info(f"🚀 Hybrid execution starting (phase={phase_label})")

            prepared_inputs = dict(self._prepare_inputs_for_phase(phase_enum, inputs))
            continuation_request = prepared_inputs.pop('_continuation', None)
            continuation_fingerprint = prepared_inputs.pop('_continuation_fingerprint', None)
            continuation_publication_guard = prepared_inputs.pop(
                '_continuation_publication_guard', contextlib.nullcontext)
            continuation_capture_observer = prepared_inputs.pop(
                '_continuation_capture_observer', None)
            continuation_request_hold = prepared_inputs.pop('_continuation_request_hold', None)
            activation_request_hold = prepared_inputs.pop('_activation_request_hold', None)
            if continuation_request is not None:
                from .continuation_contract import validate_request
                from .continuation_executor import get_continuation_executor
                continuation_request = validate_request(continuation_request)
                continuation_executor = get_continuation_executor()

            loop = asyncio.get_running_loop()

            # TIER 2 OPTIMIZATION: Remove lock from planning (read-only operation)
            # Planning doesn't modify VMU state, so no lock needed.
            # The plan here is used only for observability (plan.semantic_summary),
            # NOT for admission — so a failed estimate must degrade to plan=None
            # rather than aborting an otherwise-valid execution. Admission control
            # fails closed separately on the real path (server._run_with_qos).
            plan_start = time.perf_counter()
            plan = None
            # A handle-only suffix has no synthetic input_ids to plan. This
            # estimator is observability only; admission and exact-size state /
            # working-copy allocation checks remain on the real execution path.
            if self.meta_simulator and not (continuation_request and continuation_request['op'] in {'resume', 'resume_heads'}):
                try:
                    plan = self.meta_simulator.get_plan(model, prepared_inputs, self.vmu)
                except MemoryEstimationError as e:
                    logger.debug(f"Meta-sim planning failed (observability only, continuing): {e}")
            timing_breakdown['planning'] = (time.perf_counter() - plan_start) * 1000

            placement_start = time.perf_counter()
            gpu_model = self._ensure_model_on_gpu(model)
            gpu_inputs = self._move_inputs_to_gpu(prepared_inputs)
            timing_breakdown['placement'] = (time.perf_counter() - placement_start) * 1000

            # Activation capture/patch directives are instructions about this
            # forward pass, not inputs to it, so they are popped before the model
            # is called. Hook installation lives in activation_hooks so this
            # module keeps only the seam.
            from .activation_hooks import ActivationSession, directives_from_inputs, values_from_inputs

            capture_budget = gpu_inputs.pop('_activation_capture_budget', 0)
            capture_budget = capture_budget if type(capture_budget) is int and capture_budget > 0 else 0
            activation_directives = directives_from_inputs(gpu_inputs)
            activation_values = values_from_inputs(gpu_inputs) if activation_directives else {}
            if gpu_inputs.get('_generation_params'):
                from .generation_projection import validate_generation_projection_request
                projection_mode = validate_generation_projection_request(
                    gpu_model, gpu_inputs['_generation_params'])
                if projection_mode != 'full' and activation_directives:
                    raise ValueError(
                        'GENERATION_PROJECTION_UNSUPPORTED: named projection cannot '
                        'be combined with activation directives')

            # Reuse the executor's long-lived compute stream. Creating a fresh
            # torch.cuda.Stream() per request cycles through PyTorch's native
            # stream pool. cuBLAS workspaces are cached by (handle, native stream),
            # so first uses can retain additional workspaces before pool reuse;
            # this does NOT establish unbounded per-request growth. On this build
            # the default non-Hopper workspace size is
            # 4096 KiB * 2 + 16 KiB * 8 = 8,519,680 bytes -- exactly the
            # increment observed in the short ring-layout captures. Validate
            # allocation ownership and bounded behavior in the memory probe;
            # the size match alone does not attribute every retained allocation.
            #
            # `self.stream_compute` is created once in __init__ and was already
            # used by the phase-executor path.
            exec_stream = self.stream_compute
            if exec_stream is not None:
                # Inputs are staged H2D on the CURRENT stream above, outside this
                # stream's scope, and nothing ordered the two. With pageable
                # source memory the copy is effectively synchronous so the race
                # is latent; it becomes live the moment inputs arrive in pinned
                # wire buffers. Order it explicitly rather than rely on that.
                exec_stream.wait_stream(torch.cuda.current_stream())
            # Completion follows this placement, not GPU visibility on the
            # host. Ring parameters may remain on CPU, so the owned execution
            # stream is authoritative; without one use the VMU placement.
            if exec_stream is not None:
                cuda_device = exec_stream.device
            else:
                placement = torch.device(getattr(self.vmu, 'device', 'cpu'))
                cuda_device = placement if placement.type == 'cuda' else None
            event = (torch.cuda.Event(enable_timing=True) if trace_admission else torch.cuda.Event()) if cuda_device is not None else None
            start_event = torch.cuda.Event(enable_timing=True) if event is not None and trace_admission else None

            execution_output = None
            # Hooks are installed for the duration of the model call and removed
            # on every exit path: a leaked hook would silently alter every later
            # request that reuses this cached model.
            activation_session = ActivationSession(gpu_model, activation_directives,
                                                   capture_budget=capture_budget,
                                                   preserve_patch_placement=preserve_patch_placement,
                                                   values=activation_values)
            head_length = None
            window = None
            forward_model = gpu_model
            if (opening_handoff and offloop_launch and cuda_device is not None
                    and compact_last_logits and not opening_timeline_path):
                from .prefill_handoff import Window
                from .stock_llama_launch import supports_plain_launch
                if supports_plain_launch(gpu_model, gpu_inputs):
                    window = Window(session_id, gpu_model, cuda_device, os.environ['DJINN_PREFILL_HANDOFF'],
                                    owner_baseline=allocator_baseline_bytes,
                                    owner_deadline=opening_handoff_deadline)
                    forward_model = window.forward
            plain_forward = continuation_request is None and not (
                gpu_inputs.get('_generation_params') and hasattr(gpu_model, 'generate'))
            head = None
            if output_head_plan is not None:
                head_length = output_head_plan.projected_length
                if head_length is not None:
                    # A handoff window owns a private projection module. Bind
                    # the admitted shape to that module on the launch path.
                    head = forward_model.lm_head
            elif last_position_head and plain_forward:
                head, head_length = _last_position_head_target(
                    forward_model, gpu_inputs, compact_last_logits, activation_directives)
            graph_key = None
            if (graph_replay and graph_placement is not None and plain_forward and head is None
                    and activation_directives and window is None and cuda_device is not None):
                from . import graph_replay as _graph_replay
                if _graph_replay.enabled():
                    graph_key = _graph_replay.plan(
                        graph_placement, gpu_model, prepared_inputs, gpu_inputs, activation_directives,
                        compact_last_logits=compact_last_logits, compact_choice_ids=compact_choice_ids)
            # A captured graph launches in about 0.2 ms of host time, so the
            # launch thread's hand-off and fence wake-up cost more than the GIL
            # time they free. Launch on the loop and poll the completion event.
            graph_inline = (graph_key is not None and _graph_replay.captured(graph_key)
                            and os.environ.get('DJINN_GRAPH_INLINE_LAUNCH', '1') == '1')
            if graph_inline:
                offloop_launch = False
            prefill_timeline = None
            if (opening_timeline_path and cuda_device is not None
                    and not activation_directives and continuation_request is None
                    and not gpu_inputs.get("_generation_params") and hasattr(gpu_model, "lm_head")
                    and hasattr(getattr(gpu_model, "model", None), "layers")
                    and "input_ids" in gpu_inputs and gpu_inputs["input_ids"].shape[-1] > 1):
                from .prefill_timeline import PrefillTimeline
                prefill_timeline = PrefillTimeline(opening_timeline_path, session_id, int(gpu_inputs["input_ids"].shape[-1]))
            def launch():
                nonlocal execution_output, continuation_result, prepared_output, event_recorded
                nonlocal compact_host_lease, compact_original_length
                nonlocal choice_device_scores, choice_scores_gathered, logits_d2h_bytes
                with torch.cuda.stream(exec_stream) if exec_stream else contextlib.nullcontext():
                    exec_start = time.perf_counter()
                    if start_event is not None:
                        start_event.record(exec_stream)
                    with self._activation_request_scope(activation_request_hold), \
                            activation_session, torch.no_grad():
                        # OSDI FIX: Support token-by-token generation with KV cache tracking
                        # For semantic scheduler, we need KV caches to be extracted and stored
                        generation_params = gpu_inputs.pop('_generation_params', None)
                        if continuation_request is not None:
                            if generation_params or activation_directives:
                                from .continuation_contract import ContinuationError
                                raise ContinuationError('mixed generation/activation directives')
                            execution_output, continuation_result = continuation_executor.execute(
                                gpu_model, gpu_inputs, owner=session_id,
                                fingerprint=continuation_fingerprint, request=continuation_request,
                                defer_completion=True, request_hold=continuation_request_hold)
                            if (continuation_capture_observer is not None
                                    and continuation_result.get('op') == 'capture'):
                                continuation_capture_observer(continuation_result['handle'])
                        elif generation_params and hasattr(gpu_model, 'generate'):
                            # ✅ FIXED: Use forward loop instead of generate() to capture KV cache
                            logger.info(f"🎯 Using token-by-token forward loop with params: {generation_params}")

                            from .generation_projection import run_generation_with_projection
                            execution_output = run_generation_with_projection(
                                gpu_model, gpu_inputs, generation_params)
                        else:
                            # Standard forward pass. With last-token logits
                            # requested, run the output head on the last
                            # position only: a 7,168-token Llama-3 prefill
                            # otherwise materialises 3.4 GiB of float32 logits
                            # that are discarded (statetenant v-* runs).
                            head_hook = head.register_forward_pre_hook(_slice_head_input) if head is not None else None
                            try:
                                if graph_key is not None:
                                    if _graph_replay.ready_for_graph(graph_key):
                                        execution_output = _graph_replay.run(
                                            gpu_model, gpu_inputs, activation_session, graph_key, exec_stream)
                                    else:
                                        with _graph_replay.observe(gpu_model, graph_key):
                                            execution_output = forward_model(**gpu_inputs)
                                elif prefill_timeline is None:
                                    execution_output = forward_model(**gpu_inputs)
                                else:
                                    with prefill_timeline.observe(gpu_model):
                                        execution_output = forward_model(**gpu_inputs)
                            finally:
                                if head_hook is not None:
                                    head_hook.remove()

                    timing_breakdown['execution'] = (time.perf_counter() - exec_start) * 1000

                    # TIER 3 OPTIMIZATION: Skip SRG analysis for decode phase (expensive and unnecessary)
                    # Decode is a simple single-token operation with predictable memory pattern
                    from djinn.core.types import ExecutionPhase
                    if phase_enum == ExecutionPhase.LLM_DECODE:
                        timing_breakdown['srg_analysis'] = 0.0
                        logger.debug("Skipped SRG analysis for decode phase (optimization)")
                    else:
                        # ✅ Phase 3: Extract and analyze SRG for lifetime-based eviction (prefill only)
                        try:
                            from djinn.frontend.core.srg_view import build_srg_view
                            srg_start = time.perf_counter()
                            srg_nodes = build_srg_view(execution_output, max_nodes=1000)

                            # Analyze tensor lifetimes for eviction priority
                            if self.phase_executor and self.phase_executor.lifetime_evictor and srg_nodes:
                                # Build edges from DAG
                                srg_edges = []
                                for node in srg_nodes:
                                    node_id = node.get('id')
                                    for inp_id in node.get('input_ids', []):
                                        srg_edges.append({
                                            'source_id': inp_id,
                                            'target_id': node_id,
                                            'tensor_id': f"{inp_id}_{node_id}"
                                        })

                                self.phase_executor.lifetime_evictor.analyze_graph_lifetimes(srg_nodes, srg_edges)
                                logger.debug(f"SRG lifetime analysis complete for {len(srg_nodes)} nodes")

                            timing_breakdown['srg_analysis'] = (time.perf_counter() - srg_start) * 1000
                        except Exception as e:
                            logger.debug(f"SRG analysis error (non-critical): {e}")

                    skel_start = time.perf_counter()
                    if return_lazy:
                        prepared_output = self._skeletonize(execution_output, session_id)
                    else:
                        selected = (self._compact_logits_candidate(
                                        execution_output, single_row=(head_length is not None
                                                                      or compact_choice_ids is not None))
                                    if compact_last_logits else None)
                        vocab = getattr(getattr(gpu_model, 'config', None), 'vocab_size', None)
                        gather = (selected is not None and compact_choice_ids is not None
                                  and type(vocab) is int and selected.shape[-1] == vocab
                                  and selected.is_floating_point()
                                  and max(compact_choice_ids) < vocab
                                  and len(compact_choice_ids) < vocab
                                  and set(execution_output) <= {'logits', 'past_key_values'})
                        if selected is None:
                            logits = execution_output.get('logits') if isinstance(execution_output, dict) else None
                            if torch.is_tensor(logits):
                                logits_d2h_bytes = (logits.numel() * logits.element_size()
                                                    if logits.device.type == 'cuda' else 0)
                            prepared_output = self._materialize_to_cpu(execution_output)
                        else:
                            from djinn.backend.runtime.host_memory import get_host_memory_budget
                            compact_original_length = (head_length if head_length is not None
                                                       else int(selected.shape[1]))
                            nbytes = int((len(compact_choice_ids) if gather else selected.shape[2])
                                         * selected.element_size())
                            compact_host_lease = get_host_memory_budget().reserve(
                                'model_step', 'compact_model_output', nbytes)
                            if gather:
                                # The gather and copy are issued on the producing stream;
                                # the existing completion event fences both operations.
                                choice_device_scores = selected[0, -1, compact_choice_ids]
                                scores = self._materialize_to_cpu(choice_device_scores)
                                prepared_output = {'choice_scores': scores}
                                if 'past_key_values' in execution_output:
                                    prepared_output['past_key_values'] = execution_output['past_key_values']
                                compact_host_lease.commit([scores])
                                choice_scores_gathered = True
                            else:
                                prepared_output = self._materialize_to_cpu(
                                    execution_output, compact_logits=selected)
                                compact_host_lease.commit([prepared_output['logits']])
                            logits_d2h_bytes = nbytes if selected.device.type == 'cuda' else 0
                    timing_breakdown['skeletonization'] = (time.perf_counter() - skel_start) * 1000

                    if event:
                        event.record(exec_stream)
                        event_recorded = True

            prepared_output = None
            if offloop_launch:
                # CUDA device/current stream are thread-local. The worker enters
                # the captured device; launch enters this long-lived stream.

                def complete():
                    nonlocal completion_joined, device_complete_at
                    if cuda_device is not None:
                        # Ring hooks issue H2D on auxiliary streams. Join the
                        # whole selected device after success OR partial launch,
                        # so abandoned lookahead copies are also terminal.
                        torch.cuda.synchronize(cuda_device)
                    completion_joined = True
                    if trace_admission:
                        device_complete_at = time.monotonic()

                plain_default = False
                if os.environ.get("DJINN_STOCK_LLAMA_LAUNCH") == "1":
                    from .stock_llama_launch import supports_plain_launch
                    plain_default = supports_plain_launch(gpu_model, gpu_inputs)
                with window.open() if window else contextlib.nullcontext():
                    await run_completion_safe(launch, complete, cuda_device=cuda_device,
                                              cpu_default_is_immutable=plain_default)
            elif graph_inline:
                launch()
                if event is not None:
                    await _poll_completion(event, loop)
            else:
                launch()
                if event and not event.query():
                    await loop.run_in_executor(None, event.synchronize)
                if trace_admission:
                    device_complete_at = time.monotonic()
            if start_event is not None:
                timing_breakdown['compute_stream_span'] = start_event.elapsed_time(event)
            if prefill_timeline is not None:
                prefill_timeline.write_after_completion()
            if event:
                torch.cuda.current_stream().wait_event(event)

            if (continuation_executor is not None and continuation_result
                    and continuation_result.get('op') in {'capture', 'capture_heads'}):
                from .state_publication import StateCompletion
                proof = (StateCompletion.from_event(event, event.device)
                         if event is not None else StateCompletion.cpu())
                with continuation_publication_guard():
                    continuation_executor.finalize_capture(
                        session_id, continuation_result['handle'], proof,
                        request_hold=continuation_request_hold)

            # D6a: captures the client asked to receive, read back under the
            # same request authority after the execution fence was joined.
            activation_values_out, activation_values_omitted = self._returned_captures(
                activation_session.returned_states, activation_request_hold)

            cleanup_start = time.perf_counter()
            if not borrowed_read:
                with self.vmu.lock:
                    self.vmu.reset_stack()
            timing_breakdown['cleanup'] = (time.perf_counter() - cleanup_start) * 1000

            duration_ms = (time.perf_counter() - start_time) * 1000
            stats = self.vmu.get_stats()
            if window and window.used:
                peak = window.owner_peak_bytes
                allocator_transient_peak_mb = peak / 1024**2 if peak is not None else None
            else:
                allocator_transient_peak_mb = _end_cuda_allocator_window_mb(allocator_baseline_bytes)
            if borrowed_read and allocator_transient_peak_mb is not None:
                from .prefill_handoff import current
                current().record["reader_transient_peak_bytes"] = round(allocator_transient_peak_mb * 1024**2)
            
            metrics = ExecutionMetrics(
                duration_ms=duration_ms,
                memory_peak_mb=(allocator_transient_peak_mb
                                if allocator_transient_peak_mb is not None else 0.0),
                memory_persistent_mb=stats.get('persistent_allocated_bytes', 0) / 1024**2,
                memory_volatile_mb=stats.get('volatile_allocated_bytes', 0) / 1024**2,
                activations_count=self._count_activations(execution_output),
                output_refs_count=1,
                success=True,
                plan_summary=plan.semantic_summary if plan else None,
                timing_breakdown=dict(timing_breakdown),
                activation_captures=activation_session.captures or None,
                activation_reads=activation_session.reads or None,
                activation_values=activation_values_out or None,
                activation_values_omitted=activation_values_omitted,
                continuation=continuation_result,
            )
            # Private producer proof for worker-side state publication. The
            # existing execution fence has already been joined above; exposing
            # it adds no event, synchronization or wire-visible metric.
            if trace_admission:
                metrics._device_complete_at = device_complete_at
                metrics._launch_context = ("stock_qualified" if plain_default else "scoped") if offloop_launch else "inline"
            metrics._state_completion_event = event if event_recorded else None
            metrics._allocator_telemetry_valid = allocator_transient_peak_mb is not None
            metrics._state_completion_device = (
                exec_stream.device if exec_stream is not None else None)
            metrics._compact_output_lease = compact_host_lease
            metrics._compact_original_sequence_length = compact_original_length
            metrics._choice_scores_gathered = choice_scores_gathered
            metrics._logits_d2h_bytes = logits_d2h_bytes

            vmu_stats = self.vmu.get_stats()
            logger.info(
                f"✅ Execution complete: {metrics.duration_ms:.1f}ms, "
                f"peak memory {metrics.memory_peak_mb:.1f}MB"
            )
            logger.info(
                f"   Timing breakdown: "
                f"plan={timing_breakdown.get('planning', 0):.1f}ms, "
                f"placement={timing_breakdown.get('placement', 0):.1f}ms, "
                f"exec={timing_breakdown.get('execution', 0):.1f}ms, "
                f"skel={timing_breakdown.get('skeletonization', 0):.1f}ms, "
                f"cleanup={timing_breakdown.get('cleanup', 0):.1f}ms"
            )
            logger.info(
                f"   VMU usage: {vmu_stats['vmu_total_allocated_mb']:.1f}MB / "
                f"{vmu_stats['vmu_total_capacity_mb']:.1f}MB "
                f"({vmu_stats['vmu_utilization_percent']:.1f}%), "
                f"persistent={vmu_stats['persistent_allocated_mb']:.1f}MB"
            )
            
            return prepared_output, metrics
        
        except BaseException as e:
            if isinstance(e, GpuCompletionUnknown):
                # The helper quarantines all launch owners; outer reservation
                # and placement exits retain their charges. Do not reset VMU or
                # abort captured state while issued GPU work is unjoined.
                from .completion_safe_launch import quarantine_if_completion_unknown
                if compact_host_lease is not None:
                    quarantine_if_completion_unknown((compact_host_lease, execution_output, prepared_output))
                logger.critical("GPU completion unknown; worker restart required", exc_info=True)
                raise
            # Ordinary forward/generation can fail after enqueuing reads but
            # before a block post-hook records slot completion. Finish issued
            # work before the caller releases the GPU guard: next-request
            # prefetch uses a different stream and may overwrite that slot.
            # This covers the selected execution stream, not failures during
            # earlier placement or recovery from a CUDA synchronization error.
            if not completion_joined:
                from .gpu_serialization import gpu_guard_owned_by_current_task
                used_joined_helper = False
                try:
                    if exec_stream is not None and gpu_guard_owned_by_current_task():
                        from .completion_safe_launch import join_inline_launch_error
                        # Inline errors otherwise lack terminal-cleanup authority,
                        # retaining traceback-owned tensors until cyclic GC. Join
                        # the whole device (including auxiliary copy streams) while
                        # admission/placement remain owned, just as off-loop does.
                        device = exec_stream.device
                        used_joined_helper = True
                        await join_inline_launch_error(
                            e, lambda: torch.cuda.synchronize(device), cuda_device=device)
                        completion_joined = True
                    elif event_recorded:
                        event.synchronize()
                    elif exec_stream is not None:
                        exec_stream.synchronize()
                except BaseException as fence_error:
                    if compact_host_lease is not None:
                        from .completion_safe_launch import (
                            mark_gpu_completion_unknown, quarantine_if_completion_unknown)
                        owners = (compact_host_lease, execution_output, prepared_output)
                        if not quarantine_if_completion_unknown(owners):
                            # The joined helper can propagate a later cancellation
                            # only after completing its fence. Other fence errors
                            # have unknown completion and retain their owners.
                            if used_joined_helper and isinstance(fence_error, asyncio.CancelledError):
                                compact_host_lease.release()
                            else:
                                mark_gpu_completion_unknown(fence_error, owners=owners)
                    raise
            if compact_host_lease is not None:
                from .completion_safe_launch import quarantine_if_completion_unknown
                if not quarantine_if_completion_unknown((compact_host_lease, execution_output, prepared_output)):
                    compact_host_lease.release()
            if continuation_executor is not None:
                if continuation_result and continuation_result.get('op') in {'capture', 'capture_heads'}:
                    continuation_executor.abort_capture(session_id, continuation_result['handle'])
            logger.error(f"❌ Execution failed: {e}")
            
            metrics = ExecutionMetrics(
                duration_ms=(time.perf_counter() - start_time) * 1000,
                memory_peak_mb=0,
                memory_persistent_mb=0,
                memory_volatile_mb=0,
                activations_count=0,
                output_refs_count=0,
                success=False,
                plan_summary=None,
                timing_breakdown=dict(timing_breakdown),
            )
            
            raise

    async def _execute_encoder_stage(
        self,
        model: nn.Module,
        encoder_inputs: Dict[str, torch.Tensor],
        session_id: str,
        state_options: Dict[str, Any],
    ) -> StageExecutionResult:
        from .state_cache import get_state_cache
        state_cache = get_state_cache()
        state_id = state_options.get('state_id') or self._generate_stage_state_id("enc")

        encoder_module = self._resolve_submodule(model, 'encoder')
        gpu_inputs = self._move_inputs_to_gpu(encoder_inputs)

        logger.info(
            f"🔷 Executing encoder stage for session {session_id} (state={state_id})"
        )
        with torch.no_grad():
            encoder_outputs = encoder_module(**gpu_inputs)

        handle = state_cache.store_encoder_state(
            session_id=session_id,
            state_id=state_id,
            encoder_outputs=encoder_outputs,
            stage=StageType.ENCODER.value,
            handle_metadata=state_options.get('handle_metadata'),
        )

        return StageExecutionResult(
            stage=StageType.ENCODER,
            state_handle=handle,
        )

    async def _execute_decoder_stage(
        self,
        model: nn.Module,
        decoder_inputs: Dict[str, torch.Tensor],
        session_id: str,
        state_handle: 'StageHandle',
        state_options: Optional[Dict[str, Any]] = None,
    ) -> StageExecutionResult:
        from .state_cache import get_state_cache, StageHandle
        state_cache = get_state_cache()
        if state_handle.stage and state_handle.stage != StageType.ENCODER.value:
            raise ValueError(
                f"Decoder stage requires encoder state, got {state_handle.stage}"
            )

        encoder_view = state_cache.get_state_by_handle(state_handle)
        decoder_module = self._resolve_submodule(model, 'decoder')
        gpu_inputs = self._move_inputs_to_gpu(decoder_inputs)
        decoder_kwargs = dict(gpu_inputs)
        # Map decoder_input_ids to input_ids for Whisper decoder
        if 'decoder_input_ids' in decoder_kwargs and 'input_ids' not in decoder_kwargs:
            decoder_kwargs['input_ids'] = decoder_kwargs.pop('decoder_input_ids')
        decoder_kwargs.setdefault('encoder_hidden_states', encoder_view.last_hidden_state)

        logger.info(
            f"🔷 Executing decoder stage for session {session_id} "
            f"(state={state_handle.state_id})"
        )
        with torch.no_grad():
            decoder_outputs = decoder_module(**decoder_kwargs)

        hidden = getattr(decoder_outputs, 'last_hidden_state', decoder_outputs)
        logits = self._apply_lm_head(model, hidden)

        return StageExecutionResult(
            stage=StageType.DECODER,
            outputs=logits,
        )

    def _resolve_submodule(self, model: nn.Module, name: str) -> nn.Module:
        """Resolve nested encoder/decoder modules."""
        if hasattr(model, 'model') and hasattr(model.model, name):
            return getattr(model.model, name)
        if hasattr(model, name):
            return getattr(model, name)
        raise RuntimeError(
            f"Model does not expose submodule '{name}' required for stage execution"
        )

    def _generate_stage_state_id(self, prefix: str) -> str:
        import uuid

        return f"{prefix}_{uuid.uuid4().hex[:12]}"

    def _apply_lm_head(self, model: nn.Module, decoder_hidden: Any) -> Any:
        """Apply model-specific LM head if available."""
        if hasattr(model, 'lm_head'):
            return model.lm_head(decoder_hidden)
        if hasattr(model, 'generator'):
            return model.generator(decoder_hidden)
        return decoder_hidden

    def _skeletonize(self, obj: Any, session_id: Optional[str] = None) -> Any:
        """
        Convert tensor outputs to RemoteRefStubs while preserving structure.
        
        Implements Output Skeletonization:
        - Tensors → RemoteRefStubs (lightweight references)
        - Dicts → Dicts of stubs
        - Tuples → Tuples of stubs
        - Lists → Lists of stubs
        - Custom classes → Preserved with stub attributes
        
        Args:
            obj: Output object (tensor, dict, tuple, etc.)
            session_id: Session ID for GC registration
        
        Returns:
            Same structure but with RemoteRefStubs instead of tensors
        """
        if isinstance(obj, torch.Tensor):
            # Generate unique reference ID
            ref_id = self._generate_tensor_id()
            
            # CRITICAL: Store tensor in global registry for later retrieval
            # This allows RemoteRefStub.to() to fetch the actual tensor data
            store_tensor(ref_id, obj)
            
            # Register with session manager for distributed GC
            if session_id:
                session_mgr = get_session_manager()
                session_mgr.register_ref(
                    session_id, 
                    ref_id,
                    size_bytes=obj.numel() * obj.element_size()
                )
                logger.debug(
                    f"Registered tensor {ref_id} with session {session_id} "
                    f"({obj.numel() * obj.element_size() / 1024**2:.1f}MB)"
                )
            
            # Create lightweight stub
            stub = RemoteRefStub(
                ref_id=ref_id,
                shape=tuple(obj.shape),
                dtype=obj.dtype
            )
            
            return stub
        
        elif isinstance(obj, dict):
            # Preserve dictionary structure
            return {k: self._skeletonize(v, session_id) for k, v in obj.items()}
        
        elif isinstance(obj, (list, tuple)):
            # Preserve sequence type
            skeletonized = [self._skeletonize(v, session_id) for v in obj]
            return type(obj)(skeletonized)
        
        else:
            # Pass through non-tensor types (strings, ints, floats, etc.)
            return obj
    
    def _generate_tensor_id(self) -> str:
        """Generate unique tensor ID."""
        import uuid
        return f"tensor_{uuid.uuid4().hex[:12]}"
    
    def _count_activations(self, output: Any) -> int:
        """Count number of activation tensors."""
        if isinstance(output, torch.Tensor):
            return 1
        elif isinstance(output, (tuple, list)):
            return len(output)
        elif isinstance(output, dict):
            return len(output)
        else:
            return 0
    
    def _ensure_model_on_gpu(self, model: nn.Module) -> nn.Module:
        """Prepare the borrowed model's current placement without retaining it.

        The model cache owns registration and retirement. A module can survive
        a placement change, so its Python identity is not a placement lease and
        cannot authorize an executor-side cache hit.
        """
        if not torch.cuda.is_available():
            return model
        gpu_model = model
        # A ring-streamed model must NOT be moved wholesale to the device: its
        # parameters are deliberately left on the host and are bound to ring
        # memory by the block hooks at forward time (resident blocks to a fixed
        # view, streamed blocks to a slot). Moving them here both duplicates the
        # resident copy and defeats streaming entirely -- for a model larger than
        # the card it simply OOMs, which is how OPT-30B failed here despite the
        # ring reporting 39 of 52 blocks streamed. Buffers are still placed: they
        # are small, are not redirected by the weight hooks, and a buffer left on
        # the host is a device-mismatch error inside the forward.
        if getattr(model, '_djinn_ring_streaming', None) is not None:
            logger.info(
                "Model is ring-streamed; leaving parameters to the block hooks "
                "and placing buffers only (no whole-model move to %s).",
                self.vmu.device,
            )
            for buffer in gpu_model.buffers():
                if buffer.device.type != 'cuda':
                    buffer.data = buffer.data.to(self.vmu.device)
            gpu_model.eval()
            return gpu_model
        first_parameter = next(model.parameters(), None)
        model_device = first_parameter.device if first_parameter is not None else None
        if model_device is None or model_device.type != 'cuda':
            logger.info(f"Moving model from {model_device} to {self.vmu.device}...")
            for param in gpu_model.parameters():
                param.data = param.data.to(self.vmu.device)
            for buffer in gpu_model.buffers():
                buffer.data = buffer.data.to(self.vmu.device)
            gpu_model = gpu_model.to(self.vmu.device)
        # Registered models are put in eval mode by the model cache and no worker
        # path switches them to training. A root-level train() is still caught
        # here in O(1); the full recursive eval() (~0.3 ms per request) runs only
        # then, or on every call with DJINN_EXECUTOR_FULL_EVAL=1.
        if gpu_model.training or os.environ.get('DJINN_EXECUTOR_FULL_EVAL') == '1':
            gpu_model.eval()
        return gpu_model

    def _move_inputs_to_gpu(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not torch.cuda.is_available():
            return inputs

        def _move(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.to(self.vmu.device, non_blocking=True)
            if isinstance(value, (list, tuple)):
                converted = [_move(elem) for elem in value]
                return type(value)(converted)
            if isinstance(value, dict):
                return {k: _move(v) for k, v in value.items()}
            return value

        return {key: _move(value) for key, value in inputs.items()}

    @staticmethod
    def _compact_logits_candidate(output, single_row=False):
        """Select only an unambiguous native mapping's dense final logits row.

        ``single_row``: the output head already ran on the last position only
        (_last_position_head), so a one-row logits tensor is the final row."""
        if not isinstance(output, dict):
            return None
        if type(output) is not dict and not type(output).__module__.startswith('transformers.'):
            return None
        logits = output.get('logits')
        if (not torch.is_tensor(logits) or logits.layout != torch.strided
                or logits.ndim != 3 or logits.shape[0] != 1
                or logits.shape[1] < (1 if single_row else 2) or logits.shape[2] <= 0
                or not logits[:, -1:, :].is_contiguous()
                or logits.is_conj() or logits.is_neg()
                or any(key != 'logits' and value is logits for key, value in output.items())):
            return None
        from djinn.core.dtype_registry import resolve_torch_dtype
        if resolve_torch_dtype(str(logits.dtype)) is None:
            return None
        return logits

    def _materialize_to_cpu(self, output: Any, *, compact_logits=None) -> Any:
        def _to_cpu(t: torch.Tensor) -> torch.Tensor:
            if t.device.type == 'cpu':
                # CPU model outputs can alias mutable parameters, inputs, or
                # reusable scratch. Delivery owns a snapshot through the final
                # socket write; keeping a borrowed tensor alive is insufficient.
                return t.detach().clone()
            # A device-to-host conversion already creates independent backing.
            # execute_with_lazy_outputs joins the completion event before return.
            return t.to('cpu', non_blocking=True)

        if isinstance(output, torch.Tensor):
            return _to_cpu(output)
        if isinstance(output, dict):
            converted = {
                # KV is authoritative worker state and is stripped by the
                # server response sanitizer. Keep it on the execution device;
                # moving it D2H here only to launch an unsynchronized H2D copy
                # in KVSessionManager created a cross-stream correctness race.
                k: v if k in ("past_key_values", "past_key_value", "pkv")
                else (_to_cpu(v[:, -1:, :]) if compact_logits is not None and k == 'logits' and v is compact_logits
                      else HybridExecutor._materialize_to_cpu(self, v))
                for k, v in output.items()
            }
            if type(output) is dict:
                return converted
            # A HuggingFace ModelOutput is a dict subclass, so rebuilding it as a
            # plain dict discarded the class. The response then could not say
            # which output type it came from, and the client could not restore
            # ``outputs.logits``. Sequence types below were already preserved;
            # mappings were not -- and only on this CUDA path, so the CPU and GPU
            # paths returned different types for the same model.
            try:
                return type(output)(**converted)
            except Exception:
                try:
                    return type(output)(converted)
                except Exception:
                    return converted
        if isinstance(output, (list, tuple)):
            converted = [
                HybridExecutor._materialize_to_cpu(self, v) for v in output
            ]
            if isinstance(output, tuple) and hasattr(output, '_fields'):
                return type(output)(*converted)
            return type(output)(converted)
        return output
    
    def execute_graph_on_slab(self,
                             operations: List[Tuple[str, List, Dict]],
                             slab_offset_map: Dict[str, Tuple[int, int]]) -> torch.Tensor:
        """
        Execute computation graph using slab allocations.
        
        Args:
            operations: List of (op_name, inputs, kwargs)
            slab_offset_map: Mapping of tensor_name -> (offset, size)
        
        Returns:
            Output tensor
        """
        logger.debug(f"Executing {len(operations)} operations on slab")
        
        # Execute operations in order
        tensor_cache = {}  # Cache computed tensors
        
        try:
            for op_idx, (op_name, inputs, kwargs) in enumerate(operations):
                # Get input tensors (from cache or create new)
                materialized_inputs = []
                for inp in inputs:
                    if isinstance(inp, str):
                        # Reference to previous tensor
                        if inp in tensor_cache:
                            materialized_inputs.append(tensor_cache[inp])
                        elif inp in slab_offset_map:
                            # Create slab view
                            offset, size = slab_offset_map[inp]
                            view = self.vmu.get_slab_view(offset, size, torch.float32)
                            materialized_inputs.append(view)
                        else:
                            logger.warning(f"Unknown tensor reference: {inp}")
                    else:
                        materialized_inputs.append(inp)
                
                # Execute operation
                logger.debug(f"Executing op {op_idx}: {op_name}")
                
                # Use compute stream
                if self.stream_compute:
                    with torch.cuda.stream(self.stream_compute):
                        result = self._execute_operation(op_name, materialized_inputs, kwargs)
                else:
                    result = self._execute_operation(op_name, materialized_inputs, kwargs)
                
                # Cache result
                tensor_cache[f"op_{op_idx}"] = result
            
            # Return last result
            return tensor_cache[f"op_{len(operations) - 1}"]
        
        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            raise
    
    def _execute_operation(self, op_name: str, inputs: List, kwargs: Dict) -> torch.Tensor:
        """Execute a single operation."""
        try:
            if op_name == 'matmul':
                return torch.matmul(inputs[0], inputs[1])
            elif op_name == 'add':
                return inputs[0] + inputs[1]
            elif op_name == 'mul':
                return inputs[0] * inputs[1]
            elif op_name == 'gelu':
                return torch.nn.functional.gelu(inputs[0])
            elif op_name == 'attention':
                # Simplified attention
                q, k, v = inputs[0], inputs[1], inputs[2]
                scores = torch.matmul(q, k.transpose(-2, -1)) / (k.shape[-1] ** 0.5)
                weights = torch.softmax(scores, dim=-1)
                return torch.matmul(weights, v)
            else:
                logger.warning(f"Unknown operation: {op_name}")
                return inputs[0]
        
        except Exception as e:
            logger.error(f"Operation execution failed: {op_name}: {e}")
            raise

    def _returned_captures(self, returned, hold):
        """Host copies of captures marked "return" (D6a), within a byte cap.

        Over the cap (DJINN_V1_CAPTURE_RETURN_MAX_BYTES, default 64 MiB) no
        value is returned and the reason is reported: the state itself stays
        persisted and owned by the session.
        """
        if not returned:
            return None, None
        from .persistent_state_store import get_persistent_state_store
        cap = int(os.environ.get("DJINN_V1_CAPTURE_RETURN_MAX_BYTES", 64 * 1024 * 1024))
        store = get_persistent_state_store()
        values, total = {}, 0
        with self._activation_request_scope(hold):
            for state_id, session_id in returned:
                value = store.read(state_id=state_id, session_id=session_id)
                total += value.numel() * value.element_size()
                if total > cap:
                    return None, f"returned captures exceed {cap} bytes"
                values[state_id] = value.detach().to("cpu")
        return values, None

    @staticmethod
    def _activation_request_scope(hold):
        """Lend a V1 request hold to the store for this forward's hooks (step 4b)."""
        if hold is None:
            return contextlib.nullcontext()
        from .persistent_state_store import get_persistent_state_store
        return get_persistent_state_store().request_scope(hold)

    def _resolve_phase(self, execution_phase: Optional[str], inputs: Dict[str, Any]) -> Optional[ExecutionPhase]:
        """Resolve execution phase from explicit hint or heuristics."""
        if execution_phase:
            try:
                return ExecutionPhase(execution_phase)
            except ValueError:
                pass
        if self.phase_executor:
            try:
                return self.phase_executor._detect_phase(None, inputs)
            except Exception:
                pass
        return None


    def _prepare_inputs_for_phase(self, phase: Optional[ExecutionPhase], inputs: Dict[str, Any]) -> Dict[str, Any]:
        # ``past_key_values`` makes a request incremental, but it does not imply
        # that the supplied suffix contains exactly one token.  Tool results and
        # other agent turns commonly append several tokens at once, all of which
        # must be evaluated against the cached prefix.  The attention mask may
        # likewise describe the complete cached-prefix-plus-suffix sequence.
        # Silently slicing either tensor changed model semantics and made every
        # multi-token continuation disagree with the resident reference.
        #
        # Callers are responsible for passing only the new suffix when using a
        # cache.  Preserve that contract verbatim for every execution phase.
        return inputs

    async def execute_stage(
        self,
        model: nn.Module,
        stage: StageType,
        inputs: Dict[str, torch.Tensor],
        session_id: str,
        *,
        state_handle: Optional['StageHandle'] = None,
        state_options: Optional[Dict[str, Any]] = None,
    ) -> StageExecutionResult:
        """
        Execute a semantic stage (encoder/decoder) with optional cached state.
        """
        if not session_id:
            raise ValueError("session_id is required for stage execution")

        stage_options = state_options or {}

        if stage == StageType.ENCODER:
            return await self._execute_encoder_stage(
                model=model,
                encoder_inputs=inputs,
                session_id=session_id,
                state_options=stage_options,
            )
        if stage == StageType.DECODER:
            if state_handle is None:
                raise ValueError("state_handle required for decoder stage execution")
            return await self._execute_decoder_stage(
                model=model,
                decoder_inputs=inputs,
                session_id=session_id,
                state_handle=state_handle,
                state_options=stage_options,
            )

        raise ValueError(f"Unsupported stage type: {stage}")


# Global executor instance
_global_executor: Optional[HybridExecutor] = None


def get_hybrid_executor() -> HybridExecutor:
    """Get or create global hybrid executor."""
    global _global_executor
    
    if _global_executor is None:
        from ..backend.runtime.unified_vmu import get_vmu
        from .meta_simulator import get_meta_simulator
        
        vmu = get_vmu()
        simulator = get_meta_simulator()
        _global_executor = HybridExecutor(vmu=vmu, meta_simulator=simulator)
    
    return _global_executor
