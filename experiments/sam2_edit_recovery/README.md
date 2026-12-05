# SAM 2 edit recovery on a shared worker

The [scheduled Djinn SAM service](position_study/arrival_study/online/optimality/service/REPORT.md) integrates workflow deadlines, capacity-aware reload admission and advance preparation. It includes the service API, A40 measurements and the dropped-reply qualification.


The [allocator and checkpoint review](position_study/arrival_study/REVIEW.md) tests the two-client reload decision at 1,000 MiB with both PyTorch allocator configurations and an opt-in host-backed Djinn checkpoint.

The [matched native and Djinn reload comparison](position_study/arrival_study/REPORT.md) measures when Alice and Bob receive correct masks under a shared A40 memory limit.

The [A40 snapshot and predictor reload study](position_study/SCHEMA_AND_RELOAD.md) compares schema omission, scoped grid references and native recovery, including what happens to two live clients at a model change.

The original CPU study below describes commit `b4340f5`. The [A40 benchmark and recovery follow-up](A40_BENCHMARK.md) covers the subsequent fixes, qualification, and matched GPU measurements.

The [model-owned position grid study](position_study/REPORT.md) measures an opt-in change to the full Djinn recovery path against matched native workers, including admission under enforced A40 allocator limits.

This is a bounded, two-frame study of the pinned SAM 2.1 Tiny video predictor.
It tests a real shirt correction, injected delivery and execution failures, and
an informed native PyTorch worker against a Djinn-backed port. It does not
claim transparent support for arbitrary SAM programs or durable recovery after
worker-process loss.

## Reproduce

From the root of this worktree, run:

```bash
python -B experiments/sam2_edit_recovery/reproduce.py
```

The command first reruns the original CPU probe and requires byte-for-byte
equality with its original JSON. It then prepares the frozen inputs, generates
an independent direct-upstream CPU oracle, starts two fresh processes for each
arm, exercises actual TCP loopback clients, and runs the independent receipt
auditor. It prints the new temporary evidence directory. Use `--out` with an
empty directory to choose a location. Nonzero exit means the original probe,
worker scenarios, or auditor failed; partial offers, errors and logs are kept.

The workspace needs the existing pinned SAM checkout, checkpoint and bedroom
frames in `../Djinn_v4_integrated_data_plane/artifacts/asplos/sam2_assets`,
the original probe in `../workload_validation_20261203/sam2_edit_retry`, the
handoff Python with PyTorch 2.8.0, and the existing `../.venv-composition`
Python with OpenCV 4.12.0/FFmpeg. `--assets` and `--cv-python` override the
locations. The CPU worker and oracle hide CUDA before importing PyTorch: with
CUDA visible, SAM's attention selection can change CPU tracked logits even
when masks still match. That initially invalid oracle was preserved separately
as `results/oracle_cpu_cuda_visible_diagnostic.json`.

## Frozen inputs and oracle

[protocol.json](protocol.json) is the frozen test protocol, SHA-256
`036e41c5ab0fce883ced616dc1a2bdf09ff5f915a5843dcd29864d6d3cfbcfb7`.
SAM is pinned to `2b90b9f5ceec907a1c18123530e92e794ad901a4`; the Tiny
checkpoint SHA-256 is
`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.
The decoded RGB hashes are:

| Input | Frame 0 SHA-256 | Frame 1 SHA-256 |
| --- | --- | --- |
| Alice: bedroom, 960 × 540 | `ae16ee1ebffeede6b9293a542f34cd747bb736845f7b957abd132a2623f03785` | `5d087f87dae6107d2f6b2a86b316bc3acfd1350d8505f1d32cfcbeeb3d13a234` |
| Bob: SAV, 480 × 848 | `707b97efe7411392c03fa52f7aa980aa72b1e5a72f26da68577e1a30d509a9fb` | `b75bdc030e33ea996c123db0ada2364db991afecae8f5eb26f94096aa9340a24` |

Alice uses object 2, positive `(200, 300)`, and the complete replacement point
list with negative `(275, 175)`. Bob uses object 1 and a constructed positive
point `(176, 504)` inside public manual masklet 1 of `sav_000001.mp4`. OpenCV
decodes the first two video frames; they are saved losslessly as PNG bytes with
`.jpg` names because the pinned predictor filters by extension and PIL reads
the format by content. The preparation script verifies the source RGB against
the model input RGB, the manual masklet, the pinned assets, and every hash.

[oracle.py](oracle.py) imports no worker code. It creates fresh predictor
states for Alice's initial-only, single-correction and double-correction
episodes and Bob's single edit. It records immediate previews and both tracked
frames separately, hashing full-resolution float32 logits and actual thresholded
uint8 masks. The scorer is independently checked against omitted and duplicate
edit outputs. Relative to one correction, omission differs by **9,239** preview
pixels and **9,010** next-frame pixels; duplicate execution differs by **345**
and **120**. A replayed native reply differs by zero, as in the preserved
original probe. These are injected recovery scenarios, not estimates of retry
frequency in the published browser.

## Mechanisms and limits

Both arms use the same JSON TCP loopback adapter, shared predictor, user
payloads, placement settings, per-session reply budget, revisions and attempt
identities. Masks and identities cross the loopback connection. An independent
instrumentation hook hashes logits at the upstream output inside the worker;
logits are not sent to clients. It records actual mask-decoder calls and uses
event barriers for fault placement.

The native arm uses a lock per session, an authority fence, immutable cached
replies, and a bounded attempt-identity table. It privately copies nested
Python containers for the pinned point-edit and tracking paths, preserving
their aliases while sharing previously existing tensors. The read-only prior
tensor assumption was inspected in the pinned SAM source and checked against
observable masks after both fault points. It is not a proof for other SAM
versions, extensions or operations.

The Djinn arm serializes the actual SAM state tree, including tensor storage
and metadata, into Djinn's manifest/payload continuation. It does not retain an
authoritative predictor-state dictionary on the side. Its loopback shim sends
an additional secure frame through the real `DjinnServer` message dispatch
branch using in-memory reader/writer objects. An explicitly installed
experimental callback takes the real worker execution guard and request hold,
passes an explicit publication guard to the registered transition, and uses
the persistent store's atomic CAS and retained transition receipt for the
new state and actual reply. The ordinary server profile does not install this
route; `_handle_connection` negotiation and a real Djinn network connection
are not exercised. The existing registered-transition guard is optional, so
this adapter supplies it deliberately. An opt-in runtime addition preserves
recorded mixed CPU/CUDA storage classes during restoration.

The port adds application-specific tree packing/unpacking, session and reply
bookkeeping, bounded 1,024-entry attempt tombstones, fault-aware admission,
and the experimental dispatch wiring. The matched reply reservation is
`4*ceil(H*W/3)+4096` bytes per edit and twice the mask term for a two-frame
track, retained until close. A request refused at the reply budget does no
decoder work; already committed replies remain replayable. The Djinn store
also has a 256 MiB store-wide receipt ceiling; that additional cross-session
limit is not exercised by the two-user comparison. A failed first open has no
published session/tombstone; an identity rejected because the intent table is
already full cannot be retained. Closing discards earlier receipts and retains
only the close tombstone. These boundaries and worker incarnations rule out a
claim of exactly-once recovery across worker restart.

The implementers were separate agents and the oracle/receipt auditor was a
third independent reviewer. Source-line counts and byte accounting describe
this implementation; they are not controlled engineering-time measurements.

## CPU verdict

Both arms passed the frozen comparison in two fresh worker processes each on
an Intel Xeon Gold 6354, Python 3.13.12 and PyTorch 2.8.0, with two PyTorch
CPU threads, FP32 and no autocast. The original probe and the independent CPU
oracle each reproduced byte-for-byte. The [independent audit](results/final_cpu/audit.json)
accepted 1,244 checks for each native process and 1,247 for each Djinn process.
It rejected the actual omitted and duplicate preview and next-frame masks and
their full-resolution logit hashes in every process.

| Scenario | Result in both arms |
| --- | --- |
| Lost Alice reply; Bob edits and tracks; fresh Alice client retries | Original Alice mask and revision 2 returned; one decoder call for the original correction and zero for replay. Bob's preview and frames, and Alice's later frames, match isolation. |
| Abort after prompt mutation | No decoder call or commit; old revision and observed masks match the initial-only oracle; a fresh correction succeeds once. |
| Abort after candidate logits | One decoder call and no commit; old revision and observed masks remain correct; a fresh correction succeeds once. |
| Raced duplicate, payload conflict, deliberate new intent | One decoder call and one revision-2 commit for the race; changed payload with the same identity is refused; a fresh identical attempt produces the double-edit oracle. |
| Owner revoked while candidate is staged | The staged edit spends one decoder call and cannot commit; the new epoch sees the old state and can commit the single-edit result. |
| Reply budget exhausted | The correction is refused before decoder execution or commit; the previous initial reply remains recoverable. |

The additional checks bind attempt identities even after an abort or a
reply-budget refusal, and show that an identical attempt remains eligible
after a one-shot abort. Every delivered mask is saved as compressed raw bytes;
the corresponding `offers.jsonl` and `events.jsonl` contain all requests,
refusals, revisions, decoder calls, fault barriers, hashes, and copy stages.
They live under [results/final_cpu/comparison](results/final_cpu/comparison).
The [run manifest](results/final_cpu/run_manifest.json) and
[oracle](results/final_cpu/oracle.json) record the reference and protocol
identities. Earlier development runs, an intentionally interrupted diagnostic,
the invalid CUDA-visible CPU oracle, and the later mixed-source intermediate
run are retained with their limitations; they are not used as the final verdict.

For Alice's accepted correction, before the dropped delivery and excluding the
later replay, the two process traces agreed on these quantities:

| Measured copy or allocation boundary | Native | Djinn |
| --- | ---: | ---: |
| Prior state tensor payload copied for staging | 0 bytes | 130,286,608-byte input continuation passes through multiple stages |
| Python staging containers allocated | 4,712 bytes, plus 224 bytes for the receipt index | Not measured as a comparable Python-container total |
| Traced state read/restore copies | Not measured as a single total | 390,868,901 bytes |
| Traced successor build/store copies | Not measured as a single total | 521,164,636 bytes |
| Mask and receipt construction events | 518,400 raw mask bytes, 691,200 base64 bytes, 691,200 ASCII bytes, and a 691,284-byte serialized receipt | 518,400 raw mask bytes, 691,200 base64 bytes, and a 691,284-byte receipt JSON |
| Extra internal Djinn request/response framing | None | 691,847 bytes |

The Djinn trace totals **914,626,268 bytes** at the instrumented copy-stage
boundaries for this correction. This is not an RSS, allocator, latency or GPU
measurement, and it excludes uninstrumented Python/backend copies, common
external transport and correctness-harness logit hashing. The counters are
not complete enough to make a symmetric total-byte comparison with native.
The 130 MB continuation includes video and cached state, so this cost is a
property of this adapter's representation, not a lower bound on every possible
Djinn implementation. On CPU, measured host/device transfers were zero.

The native worker is the simpler successful offer for this bounded workload:
it achieves the same tested recovery behavior without serializing the full
SAM continuation. The Djinn experiment does carry the real edit through its
ownership and publication machinery, but its adapter recreates substantial
application-specific recovery logic, and acceptable performance cost has not
been established. These results close the current portability claim at that
qualified point; they do not establish a resource advantage for Djinn.

The worker files are 459 physical lines for native and 669 for Djinn,
including comments and instrumentation. The shared-runtime diff is +42/-1
lines in `registered_transition.py` and +8 lines in `server.py`; the runtime
additions include recorded-device restoration, copy observation and the opt-in
dispatch hook. These counts are descriptive and do not measure development
time. The original simple reply dictionary remains the diagnostic control in
the preserved probe; it does not establish rollback of a partially mutated
edit.

## A40 owner smoke

After the CPU pass above, the GPU owner can run this single command from the
worktree, selecting the intended physical device through `CUDA_VISIBLE_DEVICES`
if necessary:

```bash
python -B experiments/sam2_edit_recovery/reproduce.py --device cuda:0 --require-device A40 --repeat 1 --offload-video-to-cpu --offload-state-to-cpu
```

It creates a same-device, same-placement oracle and runs one fresh process per
arm. The worker logs include Bob's actual open/edit/track decoder execution
and synchronized allocated-before, allocated-after and peak CUDA allocation;
logit-hash instrumentation records its own device-to-host bytes. The Djinn
continuation store is on the worker device even when recorded SAM state is
offloaded to CPU. The adapter restores a recorded CUDA *class* to the current
device, so this smoke is restricted to logical `cuda:0`. No A40 result is
claimed here. The logit instrumentation affects allocation and transfers, so
the smoke is a correctness check, not a performance measurement. Showing that
parking helps Bob requires a separate matched resident-versus-parked GPU
comparison at equal budgets.

The existing registered-transition, fencing and state-program keepalive
regressions passed: **37 tests** in the handoff's `.venv-a40-py311`. The new
experiment Python files pass the repository's configured Ruff checks. The two
modified shared-runtime files have 27 Ruff findings already present at the
base commit and no new findings.
