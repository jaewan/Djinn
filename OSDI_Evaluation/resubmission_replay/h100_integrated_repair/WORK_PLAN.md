# Integrated runtime repair and owned result delivery

User authorization (2026-09-10): address the measured output-delivery bottleneck
and the critical audit findings, use subagents, plan the integrated architecture
first, implement and test. Starting clean commit:
`c288cd00c5ff3296a1569653269353a4f4ac181c`. Local topic branch:
`h100-integrated-runtime-repair`. The reviewed runtime beneath the audit record
is `858cc991ba03cc4298b9a27fe93af31cc2aa67d3`.

## Architectural contracts

1. A completed server result has an explicit backing owner through transmission.
   Framing metadata and bounded views are sent without constructing complete
   tensor bytes or joined response bodies. Client tensor storage is allocated
   once and filled directly; only complete, validated independent tensors are
   published. No response pooling/borrowing across client calls, sampled logits,
   output memoization or reduced endpoint. Preserve existing wire-v2 bytes for
   supported response structures where possible, with old/new compatibility
   checks and bounded refusal of malformed or unsupported structures.
2. Cache immutable plans with invocation-specific bindings. Model identity
   includes full persistent state and metadata; placement cannot bypass identity.
   Preserve native promotion/errors, mutation and layout semantics. Clearly
   refuse unsupported legacy capabilities rather than silently falling back to
   an unrelated or incomplete implementation.
3. A transition owns its worker, completion fence, reservation and live
   generation through commit/rollback. Cancellation cannot release exclusion
   over unfinished work. Session admission/publication, borrower generations,
   export freezes and coalesced waiters follow the same ownership principle.
4. Admission counts owned/pending backing, alignment padding and defensive
   snapshots. Result/request buffering and cleanup have explicit bounds. Preserve
   immutability checks, version/epoch fences and external historical receipts.

## Parallel ownership

- Root: result codec/segmented sender/direct receiver, coordinator RPC cleanup,
  production server integration, old TCP framing repair/refusal, shared
  performance harness, baseline output-transfer fairness and final integration.
  Root alone edits `server.py`, `coordinator.py`, `model_execution_serializer.py`,
  `dtype_registry.py`, wire modules and evaluation packages.
- Frontend agent: F1–F8 (plans/bindings, dtype, mutation/layout, async capture,
  GraphCache lock, incomplete optimizers, public execute_model). Own frontend,
  `executor.py`, `graph_cache.py`, optimizer implementation and `djinn/__init__.py`.
- State/identity agent: S1–S5/S7 and M3/M4. Own model fingerprint/client manager,
  ModelCacheV23 identity logic, persistent store/session manager, old registry and
  presence hints. Propose server registration edits to root rather than editing
  shared server source. Add bounded replay/export accounting where contracts allow.
- GPU/ownership agent: G1–G4 and S6. Own KV transitions, ring relocation/hooks,
  VMU alignment, swap backing accounting and model-switch coordinator. Review
  selected CPU-result lifetime; root owns result-delivery integration. Account
  Tensor Process guard snapshots without weakening certification.

All agents add focused regressions and preserve source/API compatibility where
correct. CPU work uses the existing Python 3.11/torch 2.8.0+cu128 environment,
hidden CUDA and one math thread. No agent launches a GPU/model/download. Shared
changes are communicated before editing; no agent commits another's work.

## Milestones and acceptance

1. Commit this plan, then implement disjoint repairs. Convert audit counterexamples
   into tests of corrected behavior, including meaningful negative controls.
   Old ring relocation may refuse unsafe bound views rather than pretending that
   arbitrary external aliases can be rebound. Unsupported training/autograd or
   legacy compiler routes must be explicit; do not expand into application discovery.
2. Integrate source and run the documented focused checkout tests plus affected
   runtime/state/frontend/protocol tests. Exercise public APIs and joined
   production sender/receiver, not just helper counters. No full suite.
3. Freeze the candidate and run clean-checkout smoke. Record exact environment,
   runtime diff and resource census. Run serialized full-size CPU loopback
   controls, preserving five independent 250 MiB tensors through close; compare
   existing delivery with the candidate using one warmup per variant and two
   observations per variant in A/B/B/A order. Record allocation, receive, decode,
   faults/RSS, copy mechanism and bounded queue/cleanup observations. No unrelated
   CPU jobs during timing; keep every failed capture.
4. Give both retained and recompute workers efficient pinned, completion-fenced
   D2H output handling under the same complete owning client endpoint. Keep their
   retained/recompute algorithms, intervention checks and admission capable.
   Record the baseline change separately; historical pageable timings cannot
   serve as the new comparison.
5. After CPU gates pass, write exact source-qualified launch commands and seal a
   prospective H100 work order before launching. Upper bound: ten serialized GPU
   acquisitions—short Djinn control; five-cut qualification for each of three
   arms; light diagnostics for each arm; one three-arm pilot (three acquisitions).
   Every next acquisition requires independent acceptance of the prior one.
   Qualification cuts remain 1/10/20/30/39; warmup and common-endpoint rules stay.
   Diagnostic cases are 1/39 after cut-10 warmup. The pilot has one observation per
   arm/cut and is exploratory. No full publication campaign or optional repeats.

Use the pinned Llama-2-13B revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`, existing verified cache and deterministic
2048-token inputs. Independently validate sealed repeated native H100 references;
do not relax atol/rtol after failures. All outputs remain [1,2048,32000] FP32 CPU
client tensors, independent and live through close. Preserve owner, intervention,
identity-after, physical lifecycle, cleanup and independent reduction gates.

The maximum planned 225 full outputs from three qualification, three diagnostic
and three pilot captures consume about 59 GB before source/log overhead; the
short control is additional and must fit a fresh resource receipt. Check free
RAM/disk before each capture. GPU work requires the existing UUID-bound exclusive
guard, deadlines and host-resolved paths. If a foreign GPU process is present,
perform CPU preparation only. No downloads/hashing/parallel CPU work during GPU
timing. Do not terminate peers or change drivers/MIG. No credentials in commands,
logs, commits or evidence. Do not modify manuscript/main, publish/force-push,
erase failures, purchase infrastructure or start a 70B/L4 campaign.

## Interpretation and completion

The existing 826 ms deep identity observation is dominated by serialization,
delivery and decode. A 1.3–1.4 s episode is an engineering hypothesis, not an
acceptance threshold or promised result. Near parity with an equally improved
retained specialist is expected; the comparative gain over recompute is measured
at the complete endpoint. Do not infer statistics from one pilot.

Finish with exact commits, per-finding disposition and regressions, hardware and
resolved environment, complete commands/artifact seals, CPU and H100 qualification
outcomes, fair three-arm measurements if admitted, and unresolved limitations.
A gate failure stops dependent launches until repaired and prospectively
re-specified; it never authorizes changing the scientific contract.

Primary API references checked during planning:
[Python 3.11 BufferedProtocol](https://docs.python.org/3.11/library/asyncio-protocol.html#buffered-streaming-protocols)
and [PyTorch 2.8 frombuffer](https://docs.pytorch.org/docs/2.8/generated/torch.frombuffer.html).
Direct receive storage still requires explicit completion and lifetime rules;
buffer ownership alone is not a transfer-completion guarantee.
