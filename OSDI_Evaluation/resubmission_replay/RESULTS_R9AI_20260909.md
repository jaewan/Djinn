# R9-AI — actual original-roster functional qualification

Packet started2026-09-09 UTC, continuing into2026-09-10. This is current-build
revalidation of the selected original evaluation families, not recovery of the
submitted cloud revisions/prompts or a publication timing campaign.

The original `/1` acquisitions started at
`655ecab8fe017347d7990b74edc53826d0bff534` with uncommitted adapters, identified
by copied source. The complete `/2` qualification uses committed source
`f369f188cfd6914aed84bc64c320dd9aef719168` on the local
`work/actual-roster-a40-20260909` branch. No production runtime file changed in
this packet. The old evidence worktree and separately operated H100 lane remain
untouched. This record is a later results-only update, not a rewrite of captures.

## Frozen assets and contract

All29 selected checkpoint/tokenizer/config files,33,527,893,321B, passed full
payload hashing and safetensors header/index checks before acquisition.

| Model | Immutable selected revision | Unique FP16 parameter bytes |
|---|---|---:|
| `meta-llama/Llama-2-7b-hf` | `01c7f73d771dfac7d292323805ebc428287df4f9` |13,476,831,232|
| `mistralai/Mistral-7B-v0.1` | `27d67f1b5f57dc0953326b2601d68371d40ea8da` |14,483,464,192|
| `microsoft/phi-2` | `810d367871c1d460086d9f82db8696f2e0a0fcd0` |5,559,367,680|

Mistral's stored BF16 weights are explicitly converted to FP16 in both arms.
Tokenizer size is not necessarily output vocabulary: Phi-2 has51,200 logits.
Actual P23/P128 token vectors were frozen before observing outputs. See
[`actual_roster/ASSET_HANDOFF.md`](actual_roster/ASSET_HANDOFF.md) for inventory,
nonpersistent-buffer and historical-identity distinctions.

The declared A40 profile has25GiB matched unique-weight/ring capacity,26GiB
Text,36GiB sampled aggregate GPU cap and4GiB free headroom,96GiB owned-group
RSS cap and16GiB host-available headroom,4GiB client RSS cap and1800s per role.
These are sampled limits, not reservations. The combined roster fits physical
A40 memory; its25GiB controlled ring intentionally requires turnover. This is
not an oversized-model capacity result.

G50 is batch1, greedy, FP16/eager, fixed50 new tokens without EOS stopping.
Every generated ID and complete raw final-step FP32 logits must equal repeated
independent native HF references exactly. P128 uses128 frozen IDs, all-one mask,
explicit positions and independently observed cache/return-dict defaults;
every raw FP32 logit at every position is compared. No tolerance fitting,
projection, prompt search or performance interpretation is selected.

Original `/1` roster scope canonical SHA256:
`66deca14866876e08f0a1c99df63d06bb07884cceb69ec07a433537dd01d5c78`.
Asset receipt SHA256:
`a37cf7a3d10b2283f8e466c1dc47fbfacb97a6e1b6944b8f5621f83d65a51ad7`.

## Acquisition register

Root: `artifacts/resubmission/r9ai_acquire_20260909T232800Z/`.
All GPU roles run sequentially in separately guarded owned process groups.

| Capture | Standing |
|---|---|
| `reference/` | Allthree G50 native references repeat exactly; guard succeeds. |
| `control/` | Allthree setup/retire; one Llama public G50 exactly matches native; guard succeeds. This is not the full trace. |
| `baseline/` | Capable pinned-host LRU completes the frozen12-request trace; complete outputs equal native; guard succeeds. |
| `public/` | **INVALID acquisition:** requests complete, but monitor timeout interrupts finalization; no final service seal. Preserved, not accepted. |
| `p128-reference/` | Allthree complete native P128 outputs repeat exactly; guard succeeds. |
| `p128-public/` | Complete; original `/1` paired reader passes13/13 checks. |
| `public_confirmation/` | **INVALID acquisition:** the single unchanged confirmation repeats the3-second monitor failure during finalization; no service seal. |

### Preserved monitor failure and bounded response

The first full public body contains all12 completed requests,24 saved output
tensors, final retirements and successful client tail. Its provisional body
audit passes29 checks. However, `public/status.json`, `source_boundary.json`
and `manifest.json` do not exist: the guard interrupted parent finalization.
The authoritative `public.status.json` sidecar records returncode-15 and a
3-second timeout of `nvidia-smi --query-gpu=...`, not a numerical mismatch.
All112 preceding census samples classify ownership consistently, with no peers.
At the last sample the driver still attributed memory to the exiting worker;
only the parent remained in the live owned host group. Final owned processes
and CUDA contexts were absent. The159.798s guard elapsed time includes cleanup
and checkpoint rehashing; it is not the duration of the failed query.

Three subsequent idle query controls took0.080–0.130s. This does not establish
the cause of the timeout. Main and the independent reader selected **at most
one unchanged full-public confirmation**, before seeing its outputs. A repeated
monitor failure stops this acquisition branch and requires prospective
instrumentation repair/requalification. The invalid run will not be retro-sealed,
deleted or used in a timing comparison. Source, numerical criteria, scope,
monitor timeout and input trace remain unchanged for that confirmation.

The confirmation repeated the failure: returncode-15, same GPU-summary timeout,
no service seal, final owned contexts absent. No further unchanged retry is
selected. Its98.304s last census again shows driver memory attributed to an
exiting worker while only the parent remains live in the owned group. The
133.188s guard duration includes final cleanup/hashing. This establishes a
repeated shutdown-aligned monitor failure, not its underlying driver cause.

### Prospective `/2` repair, not retrospective qualification

Scope/guard `/2` record a30-second finite limit per driver query, a nominal
1-second loop period, individual query start/end/durations and actual snapshot
windows/gaps. Timeout, parse or subprocess failure still invalidates capture.
Two sequential queries are not an atomic observation and can take up to60seconds;
neither1Hz coverage nor absence of sub-sample interference/peaks is claimed.
The active role deadline must also bound query waiting. Checkpoints, full
numerical criteria, inputs and all resource budgets remain unchanged.

Following independent review, the first new-policy full public role is a single
bounded monitor/teardown diagnostic. If it succeeds, fresh native, baseline and
P128 roles follow under identical source. There is no further automatic timeout
escalation, no mixing of `/1` and `/2` arms, and no retrofit of old seals. The
original `/1` P12813/13 result and98-test/102-subtest CPU run remain preserved
at their original source; they are not represented as validation of `/2`.

The combined `/2` preparation passes141 focused CPU tests plus175 separately
counted subtests in18.27s, with CUDA hidden. Raw JUnit is
`monitor_v2/cpu_focus.xml` under the acquisition root. Controls include finite
query limits, missing/failed/late observations, non-atomic sample windows,
remaining-role deadline clipping and rejection of old or altered monitor
contracts. This demonstrates the tested distinctions, not exhaustive correctness.

## Completed `/2` qualification

The new scope is `artifacts/resubmission/r9ai_scope_monitor_v2/roster.json`,
canonical SHA256
`1f183d099bb68acf17560ea7f35ba326b0d287fa5da18d12f928ba7e94ad2fba`.
An explicit metadata comparison verifies that only the schema and two monitor
fields differ from `/1`; checkpoints, inputs, trace and resource/numerical
contracts are identical. Fresh captures are under `monitor_v2/` within the
acquisition root. No old reference, baseline or public output supplies either
new paired qualification.

| Gate | Independent result |
|---|---|
| G50 native / capable pinned-host LRU / real public path | **36 PASS, 0 FAIL, 0 UNEVALUATED**; all12 outputs per compared arm, all50 IDs and complete FP32 final logits |
| P128 native / real public path | **13 PASS, 0 FAIL, 0 UNEVALUATED**; every128-position raw FP32 output for allthree models |
| Final focused CPU controls | **141 passed +175 subtests**, no failures/skips; no full-suite claim |

Every accepted role is sealed and passes its source and revised guard checks.
Both paired readers independently recheck complete copied inputs, source and
guard sidecars at their evaluation boundaries. Numerical, physical placement,
ownership, turnover, copy accounting, actual cache geometry, close and cleanup
checks pass. The P128 cache lengths are128; actual KV bytes are67,108,864
(Llama),16,777,216(Mistral) and41,943,040(Phi). These are GPU-free public clients,
not in-process calls disguised as service execution.

All roles ran on A40 UUID `GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`,
driver560.35.03, Python3.11.0, torch2.8.0+cu128, transformers4.44.2.
All five guards record successful owned-process cleanup and zero final compute
contexts, with no sampled foreign GPU process. Sampling is not a claim about
unobserved peaks or transient interference.

| Fresh role | Census samples | Maximum query(s) | Maximum completed-sample interval(s) |
|---|---:|---:|---:|
| Native G50 |79|0.081|1.157|
| Capable baseline |200|2.896|3.960|
| Public G50 |116|2.494|3.557|
| Native P128 |72|0.075|1.154|
| Public P128 |93|1.622|2.708|

**No new query exceeded3seconds.** Therefore the new successful captures do not
causally establish that the longer timeout enabled completion. The public G50
maximum query started6.673s after the final close ACK,5.023s after final public
retirement and3.499s after the client tail. That localizes its observation to
post-request finalization; it does not diagnose the driver. The two original
timeouts remain right-censored failed acquisitions. The new monitor improves
visibility and establishes its bounded functional behavior, not immunity to
future stalls or guaranteed1Hz monitoring.

### Diagnostic resource consequence, not a latency result

Independent per-event sums match every recorded request scalar:

| Request-only quantity | Capable baseline | Djinn public |
|---|---:|---:|
| Hits / misses / evictions |6 /6 /4|6 /6 /4|
| Weight H2D bytes |67,039,326,208|67,039,326,208|
| Eviction weight D2H bytes |0|46,996,494,336|
| Auxiliary-buffer H2D bytes |16,814,592|16,814,592|
| Auxiliary-buffer D2H bytes |0|8,415,744|

These are Python copy-API byte observations with completion fences, not hardware
PCIe counters. The public6,854-event ledger partitions exactly into2,070 setup,
3,912 request and872 final-retirement events. Request-only totals exclude setup
and final retirement. The identical cache histories do not imply identical cost:
Djinn reconstructs resident host weights during retirement; the capable baseline
retains its immutable host image. This warrants measurement in the next pilot,
not an optimization or a latency-share claim from byte arithmetic alone.

### Source and custody

Committed source passed clean-checkout CPU smoke:15 existing entrypoints,
167 project module paths; separately all five new entrypoints resolve inside
the clean checkout (20 imported project module paths). CUDA remained
uninitialized. This is not a fresh dependency installation or H100 test.

Copy-only evidence custody is indexed by
[`R9AI_CUSTODY_20260910.json`](R9AI_CUSTODY_20260910.json). Its linked manifest
is authoritative. The packet includes both failed acquisitions, successful
old-scope results, all new role/reader captures, scopes, asset receipts, tests
and executed source. Model payloads remain in the separately hashed HF cache;
credentials are not copied. Same-disk protection is not independent storage.

## Interpretation and remaining gates

R9-AI is closed for the selected actual-model A40 G50/P128 functional contract.
This moves §14.53 beyond tiny stand-ins to the actual selected original model
sizes. It does not fill the original performance tables.

This packet cannot reinstate old switching/capacity speedups, qualify H100/L4,
or establish comparative C2/C3 value. It supplies actual-model correctness
gates needed before the retained original evaluation campaign. The next scope
must separately implement the actual200-request trace and bounded-memory
repeated P128 measurement, with diagnostic hooks excluded from any subsequently
qualified timing mode. The original overhead roster includes GPT2; Mistral
coverage does not replace that same-build cell. Actual13B cloud qualification
and an adequately provisioned actual70B/L4 host remain separate work. The
parallelizable next order is
[`campaign_readiness/WORK_ORDER_R9AJ_20260910.md`](campaign_readiness/WORK_ORDER_R9AJ_20260910.md).
