# R9-AI — actual original-roster functional qualification

Packet started2026-09-09 UTC, continuing into2026-09-10. This is current-build
revalidation of the selected original evaluation families, not recovery of the
submitted cloud revisions/prompts or a publication timing campaign.

Source starts at `655ecab8fe017347d7990b74edc53826d0bff534` on the local
`work/actual-roster-a40-20260909` branch. The new adapter, protocol, guard and
independent reader are uncommitted during acquisition; copied source and file
manifests identify their actual bytes. No production runtime file changed in
this packet. The old evidence worktree and separately operated H100 lane remain
untouched.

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

Frozen roster scope canonical SHA256:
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

## Interpretation and remaining gates

Final paired readers and custody are pending at this entry. Preparation and
body checks are not a substitute for their guard/source/output gates.

This packet cannot reinstate old switching/capacity speedups, qualify H100/L4,
or establish comparative C2/C3 value. It supplies actual-model correctness
gates needed before the retained original evaluation campaign. The next scope
must separately implement the actual200-request trace and bounded-memory
repeated P128 measurement, with diagnostic hooks excluded from any subsequently
qualified timing mode. The original overhead roster includes GPT2; Mistral
coverage does not replace that same-build cell. Actual13B cloud qualification
and an adequately provisioned actual70B/L4 host remain separate work.
