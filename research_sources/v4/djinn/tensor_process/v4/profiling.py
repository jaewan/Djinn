"""Opt-in NVTX ranges for *unmeasured* V4 causal-path inspection.

These markers are deliberately disabled unless ``DJINN_V4_NVTX=1`` is set
before the worker imports V4. They are not benchmark instrumentation: timing
uses the frozen event/host-span protocol and profiler runs are excluded from
its evidence. Keeping the switch process-static prevents a controller from
enabling instrumentation mid-campaign.
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterator, Mapping

import torch


NVTX_ENABLED = os.environ.get("DJINN_V4_NVTX", "") == "1"

# These names are part of the runtime's measurement ABI.  Keeping them here,
# rather than accepting an arbitrary callback supplied by an experiment,
# prevents tracing from injecting code into issuer and completion threads.
TAX_ABLATION_HOST_SPAN_NAMES = (
    "admission_and_ledger_reservation",
    "queue_submission",
    "queue_residence",
    "dequeue_to_device_issuance",
    "terminal_event_polling",
    "reactor_wakeup",
    "publication_preparation",
    "publication_commit",
    "future_completion_and_caller_wakeup",
    "output_handle_construction",
)
CAUSAL_HOST_SPAN_NAMES = (
    "request_auth_hash", "replay_lookup", "attempt_permit",
    "ingress_reserve", "ingress_h2d", "residency_lease",
    "candidate_repair", "compiled_region_submit", "terminal_observation",
    "successor_validation", "resource_prepare", "authority_publication",
    "output_resolution", *TAX_ABLATION_HOST_SPAN_NAMES,
    "unattributed_outer_residual",
)
_CAUSAL_HOST_SPAN_INDEX = {
    name: index for index, name in enumerate(CAUSAL_HOST_SPAN_NAMES)
}

# The v2 attribution stage vocabulary, mirrored from
# ``experiments/v4/a1_attribution_v2_protocol.md`` §1. It is declared here for
# the same reason ``CAUSAL_HOST_SPAN_NAMES`` is: the runtime must not accept a
# name table supplied by an experiment, because ``begin``/``end`` run on the
# issuer and completion-reactor threads. ``djinn`` never imports
# ``experiments``, so the vocabulary is duplicated rather than imported, and
# ``tests/test_v4_a1_attribution_v2_producers.py`` refuses any drift between
# this tuple and ``a1_attribution_v2_schema.STAGE_NAMES``.
#
# These names are a SEPARATE CHANNEL from ``CAUSAL_HOST_SPAN_NAMES`` and are
# deliberately not merged into one index. Two names --
# ``successor_validation`` and ``authority_publication`` -- occur in BOTH
# tables while denoting intervals at different granularity: the v1 spans are
# the narrow runtime operations already recorded on the reactor thread, and
# the v2 stages are the coarser attribution stages of §1.2. A single index
# keyed by bare name would give both meanings one slot, and because ``begin``
# marks a recorder invalid when a slot is reopened, the v1 span and the v2
# stage would destroy each other. Separate channels are what makes it
# impossible for v2 recording to perturb the frozen v1 export.
ATTRIBUTION_V2_COMPARABLE_STAGES = (
    "request_preparation",
    "input_readiness",
    "state_binding",
    "compiled_submission",
    "successor_state_work",
    "terminal_host_wait",
    "physical_commit",
    "caller_return",
)
# ``output_custody`` and ``output_handle_install`` are both V4-only and both
# describe this arm's output path, on different threads: the handle is
# installed on the completion reactor, and the value is resolved out of the
# publication on the caller thread after ``future.result()`` returns. No other
# arm has a resolution step, because on those arms the caller already holds
# the artifact, so ``output_custody`` is not a comparable name.
ATTRIBUTION_V2_V4_ONLY_STAGES = (
    "permit_admission",
    "successor_validation",
    "ledger_transfer",
    "authority_publication",
    "output_handle_install",
    "output_custody",
)
ATTRIBUTION_V2_STAGE_NAMES = (
    ATTRIBUTION_V2_COMPARABLE_STAGES + ATTRIBUTION_V2_V4_ONLY_STAGES
)
_ATTRIBUTION_V2_STAGE_INDEX = {
    name: index for index, name in enumerate(ATTRIBUTION_V2_STAGE_NAMES)
}


@dataclass(frozen=True)
class HostSpan:
    """Deeply immutable host interval exported after an attribution attempt."""

    name: str
    start_ns: int
    end_ns: int
    thread_id: int

    def as_mapping(self) -> Mapping[str, int | str]:
        """The v1 measurement span shape: exactly name, start_ns and end_ns.

        This is an ABI. ``ArmObservation`` rejects a span mapping whose key set
        is anything other than these three
        (``experiments/v4/n1_harness.py``), and every v1 consumer downstream of
        it reads spans in this shape. Thread identity is exported separately by
        ``as_attribution_mapping`` so that adding it cannot disturb them.
        """
        return MappingProxyType({
            "name": self.name, "start_ns": self.start_ns, "end_ns": self.end_ns,
        })

    def as_attribution_mapping(self) -> Mapping[str, int | str]:
        """The v2 attribution span shape, which additionally carries the thread.

        ``a1_attribution_v2_schema`` needs the recording thread to tell nesting
        from cross-thread overlap: a span that merely sits inside another one's
        wall-clock window did not consume that thread's host time, so it must
        not be subtracted from it.
        """
        return MappingProxyType({
            "name": self.name, "start_ns": self.start_ns, "end_ns": self.end_ns,
            "thread_id": self.thread_id,
        })


@dataclass(eq=False)
class CausalHostRecorder:
    """Fixed, non-throwing runtime-owned recorder for attribution runs only.

    Recording errors are retained as an invalid disposition and reported by
    ``seal`` outside the runtime operation.  They never replace a transition's
    real exception or alter authority publication.

    The recorder carries TWO INDEPENDENT CHANNELS over two disjoint name
    tables, and exports them through two separate methods.

    ``begin``/``end``/``seal`` are the frozen v1 channel over
    ``CAUSAL_HOST_SPAN_NAMES``. ``begin_stage``/``end_stage``/``seal_stages``
    are the v2 attribution channel over ``ATTRIBUTION_V2_STAGE_NAMES``. The
    channels share only ``_lock``, which provides mutual exclusion and carries
    no state: the slot arrays, the invalid disposition and the sealed flag are
    per channel.

    That separation is the whole point rather than an implementation detail.
    Every v1 consumer downstream of ``seal`` performs EXACT set equality on
    the emitted span names -- ``evidence_schema.validate_sample``,
    ``evidence_schema``'s attribution-config check, and
    ``tests/test_v4_kv_controller.py`` all do -- and
    ``a1_prefreeze_schema.build_attribution_table`` raises ``KeyError`` on a
    name it does not know. Recording a v2 stage therefore must not be able to
    add a name to, remove a name from, or invalidate the v1 export. Because
    ``seal`` reads only the v1 arrays and ``_invalid``, and a v2 stage can
    only ever touch the v2 arrays and ``_stage_invalid``, it cannot: the v1
    sealed set is a function of the v1 ``begin``/``end`` calls alone.

    Two names, ``successor_validation`` and ``authority_publication``, appear
    in both tables at different granularity. Channel separation is what lets
    the narrow v1 span and the coarse v2 stage of the same name coexist on one
    recorder instead of marking each other invalid.
    """

    _starts: list[int] = field(
        default_factory=lambda: [-1] * len(CAUSAL_HOST_SPAN_NAMES),
        init=False, repr=False,
    )
    _ends: list[int] = field(
        default_factory=lambda: [-1] * len(CAUSAL_HOST_SPAN_NAMES),
        init=False, repr=False,
    )
    # The thread that opened each span. Several of these spans deliberately
    # begin on one thread and end on another -- queue_residence,
    # reactor_wakeup and future_completion_and_caller_wakeup all hand off
    # between the caller, issuer and reactor threads -- so the recorded
    # identity has to be one of the two by convention. It is the beginning
    # thread, because that is the thread whose host time the span starts
    # consuming and the thread against which v2 resolves nesting: a span is
    # nested in another only if they share a thread, and the enclosing span is
    # the one that was already open on that thread when this one opened.
    # Taking the ending thread would attribute a handoff to whichever thread
    # happened to pick the work up.
    _threads: list[int] = field(
        default_factory=lambda: [-1] * len(CAUSAL_HOST_SPAN_NAMES),
        init=False, repr=False,
    )
    _invalid: bool = field(default=False, init=False, repr=False)
    _sealed: bool = field(default=False, init=False, repr=False)
    # The v2 attribution channel. Separate slot arrays, separate invalid
    # disposition and separate sealed flag, so that neither a v2 recording
    # error nor a v2 seal can change what the v1 ``seal`` returns or whether
    # it raises. The flags in particular must stay separate because the V4
    # controller seals the v1 channel into ``ArmObservation.host_spans`` while
    # the caller-side ``caller_return`` stage is still open.
    _stage_starts: list[int] = field(
        default_factory=lambda: [-1] * len(ATTRIBUTION_V2_STAGE_NAMES),
        init=False, repr=False,
    )
    _stage_ends: list[int] = field(
        default_factory=lambda: [-1] * len(ATTRIBUTION_V2_STAGE_NAMES),
        init=False, repr=False,
    )
    _stage_threads: list[int] = field(
        default_factory=lambda: [-1] * len(ATTRIBUTION_V2_STAGE_NAMES),
        init=False, repr=False,
    )
    _stage_invalid: bool = field(default=False, init=False, repr=False)
    _stage_sealed: bool = field(default=False, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False,
    )

    def begin(self, name: str) -> None:
        index = _CAUSAL_HOST_SPAN_INDEX.get(name)
        now = time.perf_counter_ns()
        thread = threading.get_ident()
        with self._lock:
            if index is None or self._sealed or self._starts[index] != -1:
                self._invalid = True
                return
            self._starts[index] = now
            self._threads[index] = thread

    def end(self, name: str) -> None:
        index = _CAUSAL_HOST_SPAN_INDEX.get(name)
        now = time.perf_counter_ns()
        with self._lock:
            if (
                index is None or self._sealed or self._starts[index] < 0
                or self._ends[index] != -1 or now < self._starts[index]
            ):
                self._invalid = True
                return
            self._ends[index] = now

    def seal(self) -> tuple[HostSpan, ...]:
        with self._lock:
            self._sealed = True
            if self._invalid or any(
                (start == -1) != (end == -1)
                for start, end in zip(self._starts, self._ends, strict=True)
            ):
                raise RuntimeError("causal host recorder is incomplete or invalid")
            return tuple(
                HostSpan(name, start, end, thread)
                for name, start, end, thread in zip(
                    CAUSAL_HOST_SPAN_NAMES, self._starts, self._ends,
                    self._threads, strict=True,
                )
                if start >= 0
            )

    def begin_stage(self, name: str) -> None:
        """Open one v2 attribution stage. Cannot touch the v1 channel."""
        index = _ATTRIBUTION_V2_STAGE_INDEX.get(name)
        now = time.perf_counter_ns()
        thread = threading.get_ident()
        with self._lock:
            if index is None or self._stage_sealed or self._stage_starts[index] != -1:
                self._stage_invalid = True
                return
            self._stage_starts[index] = now
            # The beginning thread, for the same reason the v1 channel records
            # it: v2 resolves nesting only within a thread, and several stages
            # deliberately begin on the caller or issuer thread and end on the
            # completion reactor.
            self._stage_threads[index] = thread

    def end_stage(self, name: str) -> None:
        index = _ATTRIBUTION_V2_STAGE_INDEX.get(name)
        now = time.perf_counter_ns()
        with self._lock:
            if (
                index is None or self._stage_sealed
                or self._stage_starts[index] < 0
                or self._stage_ends[index] != -1
                or now < self._stage_starts[index]
            ):
                self._stage_invalid = True
                return
            self._stage_ends[index] = now

    def seal_stages(self) -> tuple[HostSpan, ...]:
        """Export the v2 attribution stages, which carry ``thread_id``.

        An arm that does not perform a stage omits it, so an empty or partial
        set is legitimate and is not an error. An incomplete stage -- begun
        and never ended -- is an error, and it refuses here rather than
        reducing into an attribution, on the same grounds as ``seal``.
        """
        with self._lock:
            self._stage_sealed = True
            if self._stage_invalid or any(
                (start == -1) != (end == -1)
                for start, end in zip(
                    self._stage_starts, self._stage_ends, strict=True,
                )
            ):
                raise RuntimeError(
                    "v2 attribution stage recorder is incomplete or invalid"
                )
            return tuple(
                HostSpan(name, start, end, thread)
                for name, start, end, thread in zip(
                    ATTRIBUTION_V2_STAGE_NAMES, self._stage_starts,
                    self._stage_ends, self._stage_threads, strict=True,
                )
                if start >= 0
            )


def begin_host_span(trace: CausalHostRecorder | None, name: str) -> None:
    """No-op when tracing is disabled; never allocates a variable log."""
    if trace is not None:
        trace.begin(name)


def end_host_span(trace: CausalHostRecorder | None, name: str) -> None:
    if trace is not None:
        trace.end(name)


def begin_stage_span(trace: CausalHostRecorder | None, name: str) -> None:
    """No-op when attribution is disabled; never allocates a variable log."""
    if trace is not None:
        trace.begin_stage(name)


def end_stage_span(trace: CausalHostRecorder | None, name: str) -> None:
    if trace is not None:
        trace.end_stage(name)


def enabled() -> bool:
    """Whether this worker was explicitly started with NVTX enabled."""
    return NVTX_ENABLED


@contextmanager
def causal_range(name: str) -> Iterator[None]:
    """Mark a fixed causal range without changing execution semantics."""
    if not NVTX_ENABLED:
        yield
        return
    if type(name) is not str or not name.startswith("djinn.v4."):
        raise ValueError("NVTX causal range must be a fixed djinn.v4 label")
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


__all__ = [
    "ATTRIBUTION_V2_COMPARABLE_STAGES", "ATTRIBUTION_V2_STAGE_NAMES",
    "ATTRIBUTION_V2_V4_ONLY_STAGES",
    "CAUSAL_HOST_SPAN_NAMES", "TAX_ABLATION_HOST_SPAN_NAMES",
    "CausalHostRecorder", "HostSpan",
    "NVTX_ENABLED", "begin_host_span", "begin_stage_span", "causal_range",
    "end_host_span", "end_stage_span", "enabled",
]
