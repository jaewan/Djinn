# R9-U: explicit projection adapter, one public-path smoke

Selected 2026-09-09 after the owner authorized the next narrow integration and
parallel agents. This is an implementation/correctness packet, not a repeated
performance or capacity campaign. R9-T's single-case measurements and failed
large-pool monitor remain unchanged. Overall scientific verdict remains NARROW.

## Scope and ownership

Pre-edit source: `artifacts/resubmission/20260909_r9u/preintegration_v1`.
Only named runtime adapter/workspace modules, generation plumbing in the
executor/server/serializer, their focused tests, this packet and the master
plan are writable. Preserve all unrelated tracked/untracked work and old
captures. No installs, checkpoint upgrades, commits, cloud or manuscript work.
Parallel agents own disjoint adapter, workspace and public-acquisition files;
main integrates, reviews and exclusively schedules GPU execution.

## Contract

`generation_projection` absent or `full` preserves the original loop and
response. Explicit `qwen2_last_position_v1` selects the pinned HF4.44.2 exact
Qwen2 greedy adapter. It narrows the head input, not decoder/cache processing,
for non-final full-prefix steps of fixed-length generation. G=1 and stopping
on EOS preserve the full first projection and its returned-logit shape.
Unknown modes and unsupported enabled combinations fail clearly; no silent
fallback. Ordinary full forward is never implicitly optimized. Named mode
requires generation, cannot combine with activation directives, and executes
under the existing process-wide GPU execution guard. All temporary hooks are
removed even on failure. Opt-in response metadata reports the actual projection
counts; default response fields do not change.

The request-shaped logits floor is a known allocation requirement, not a total
workspace predictor. Admission uses the maximum of that floor and the existing
phase high-water. Never lower the shared scalar or the 2.5GiB safety margin.
Thus this packet does NOT remove coarse-phase over-reservation or establish
increased resident capacity; it prevents an obvious full-logit underestimate
after a smaller request. Other decoder/KV/runtime transients remain relevant.
Compatibility: default/full Qwen generation may now refuse earlier under low
headroom when that known logits floor exceeds the old historical estimate.
Output semantics remain unchanged; admission behavior is intentionally stricter.

## CPU gate, before GPU

Exercise actual tiny Qwen forwards/production loop: default/full delegation,
enabled projection counts, G1/EOS bypass, pending-token continuation, hook
cleanup and ordinary restoration, unknown/unsupported requests. Test both real
wire allowlists and response metadata, plus actual reservation-controller
refusal under a known full-logit shortfall with mocked CUDA counters. Mutations
must discriminate dropped option, missing pending state or corrupt payload.
Run focused CPU tests only, with CUDA hidden. Source-capture all executed files.

## One bounded public acquisition

Pinned model/revision/FP16/SDPA and original 8K case0 are unchanged from R9-S.
This is a known diagnostic case, not blind task validation. Use one real
DjinnServer and a GPU-free client over the real wire. Ordinary and opt-in G=2
use separate sessions and their own actual generated histories. Each does
first visit, worker observation, IO_WAIT, physical cache/host observation,
COMPUTE, pending-plus-eight-tool-token continuation, worker cache-length check,
close and absence check. Do not infer parking/cleanup from ACKs alone.

Also compare short-prefix G1 and forced-first-token-EOS ordinary/opt-in pairs,
and repeated short ordinary forwards after opt-in calls to expose leaked hooks.
Ten serving calls in one acquisition; no latency repetitions, fleet matrix or
new baseline arm. Save full decoded responses and actual payload tensors before
reducing. Record invocation, source files, pinned identity, worker observations,
process exits and bounded monitored cleanup. Use the R9-T asynchronous monitor
with unchanged 5-second census timeout and host/foreign-process fuses. Its
large-pool qualification remains unresolved; this small-pool smoke cannot close
it. Preserve any failed acquisition; a repeat requires a diagnosed repair and
an explicit recorded reason, never re-rolling a numerical result.

## Evidence and decision

Re-read tensors independently. For long G2 visits require exact delivered IDs,
final vectors and causal prefixes against the sealed R9-S cached-native record;
re-bind each chosen token to its existing qualified FP32 witness under the
unchanged 0.05-nat rule. Those are reused witnesses, not new FP32 acquisitions.
Check full-prefix shapes/values and actual early stopping in bypass pairs,
pending boundaries, no KV in decoded response, observed placement and cleanup.
No interpretation of a green helper alone as qualification. Mutation-check the
reducer's load-bearing checks on copies/in-memory data, never edit raw captures.

A pass retains the disabled-by-default named adapter for this bounded contract.
It is not general bit identity: changed GEMM shape can change near-tie tokens.
Do not claim an end-to-end speedup from one smoke or forecast an 80-session
resident ceiling. Large-pool observation and pressure-specific memory reuse are
separate open gates before any future comparative matrix. Preserve/copy-verify
the packet outside worktrees; same-disk custody is not independent replication.
