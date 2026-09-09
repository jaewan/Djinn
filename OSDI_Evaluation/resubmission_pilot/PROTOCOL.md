# R7 bounded application pilots — frozen before model outcomes

2026-09-06. Authority: owner's instruction to execute the two comparisons
following R6. This is a controlled benchmark/qualification packet, not a
production trace, an approved paper headline, or a change to the C2 route.
Preserve the existing environment and dirty worktree. No commits or driver
changes. GPU tasks run sequentially with the existing resource locks.

## Scientific boundaries

First qualify task content and numerical execution. Then qualify the proposed
incumbent in a separate environment. Do not force an obsolete baseline merely
to match Djinn's dependencies. If an ABI/runtime obstacle remains, record it
and continue independent in-scope work; do not call a substitute SOTA.

Paper acceptance thresholds (`delta_min`, `tau_max`, application SLO) remain
unset. Descriptive cost measurements do not need to invent those thresholds.
Diagnostic response-threshold curves, if run, use 1/5/15/30 seconds fixed here,
not a post-hoc selected headline threshold. Closed-loop/synchronized-return
conditions are engineering workload choices, not observed user timing.

## C2 quality pilot

Use the first 12 conversations in the already pinned ConvFinQA development
split, in source order, including every turn. These are calibration examples,
not a held-out accuracy claim. Model: Qwen/Qwen2.5-7B-Instruct at
`a09a35458c702b33eeacc393d103063234e8bc28`, fp16, eager attention, greedy,
EOS termination, cap 128 generated tokens. Context budget 8192; over-budget
turns are recorded failures, not silently truncated/excluded.

The model emits one JSON arithmetic expression; a bounded AST calculator
executes it. The actual previous expressions and calculator results remain in
conversation history. No gold answers/programs appear in the prompt. Full
document text/table is supplied once. This is tool-assisted financial QA,
not the earlier five-local-document retrieval instance.

Scoring: strict one-object JSON schema, finite calculator result, absolute
error <= 0.0001 against `exe_ans_list`. Ratios are fractions; multiply by 100
only when explicitly requested. This is a declared numeric-answer scorer,
not the dataset's program-equivalence evaluator. Report all failures, emitted
expressions, outputs and exact tokens. No selecting successful conversations
for subsequent performance without declaring a new selection protocol.

Native execution recomputes the complete canonical chat transcript per turn:
it is a correctness/content reference, NOT the performance comparator. No
state-residency or timing-opportunity claim follows from this arm.

## C3 task and reuse pilot

Use GPT-2 `607a30d783dfa663caf39e06633721c8d4cfcd7e`, fp16/eager.
Construct 16 declared indirect-object name-pair cases (eight pairs in both
orders), without filtering model failures. Clean prompts name A/B and repeat B;
corrupt prompts repeat A. Measure the logit difference A minus B at the final
position. Capture only the final-position output at blocks 3, 6 and 9.
One-token names and prompt-length alignment are checked, not assumed.

The screening set is the first eight cases. Select the block with largest mean
clean-state patch effect on the corrupted logit difference; break ties by block
index. Report its effect on the remaining eight cases. This is a small causal
analysis, not a new ML method or a demonstrated human waiting distribution.

Compare independent native hooks, the actual Djinn capture/store/park/borrow/
patch components, and a selected-state CPU-retaining actor. A component run is
not a public service run. Later wire comparisons must use real clients and the
same completed-request boundaries and output reduction. Allow a bundled
specialist when no external decision is required. No extra state or sleeps to
manufacture a density advantage; C3 does not require a second density win.

Exact fp16 output vectors are the matched-path oracle. Independent repeated
native forwards identify nondeterminism; a mismatch is a qualification failure,
not permission to widen epsilon. Measure complete analysis/operation costs,
actual retained bytes and cleanup. Keep quality and cost verdicts separate.

## Resources and provenance

Use one idle A40, GPU-process census before and throughout runs; no unrelated
process termination. Capture complete executing sources, tracked patch, command,
model/dataset identity, environment and all attempts in fresh output paths.
Record setup separately. No full GPU performance suite beside a measurement.
Only finish comparisons whose correctness and comparator gates pass; explicitly
report remaining obligations. Update the master plan with observed outcomes.

## Execution corrections before comparison

C3 attempt 1 failed before loading weights: the protocol/source transcribed
GPT-2's revision with an extra trailing `d`. Corrected from the actual cached
40-character ref, not by choosing a different model.

C2 attempt 1 completed 42 turns with 3 scorer passes. It is retained, but is not
a raw-greedy reference: HF inherited the checkpoint's repetition_penalty=1.05,
which Djinn's generation loop does not implement. Subsequent raw-greedy runs
explicitly set repetition_penalty=1, temperature=1, top_p=1, top_k=0. This is
a matched-semantics correction, not a relaxation of the scorer or exclusion of
bad examples. Precision/configuration controls precede interpreting quality.

Fixed-input controls completed: both fp16 settings (penalty 1.05 and 1.0)
produce malformed outputs on both selected inputs; both bf16 settings produce
valid correct expressions. This does not isolate the numerical root cause.
Qualify the SAME complete 12-conversation set at bf16/raw greedy, without
changing the prompts, scorer or filtering. A subsequent service comparison must
use bf16 in both arms and qualify the worker's actual precision. The existing
worker hardcodes fp16 on HF load, so native bf16 quality alone does not qualify
Djinn. This is separate from the already fixed fp16 OPT capacity scope.

Incumbent import probe 1 used an obsolete extension module name (`c_ops`). The
installed source names it `cuda_ops`; repair the probe, not the environment.

C3 wire attempt 1 failed before execution: the ghost forward accepts tensor
inputs, not `use_cache=False` as a bool in its input dictionary. Omit that
unsupported argument; explicit generic phase still prevents retained KV.
The actor uses the same model default (`use_cache=True`). Any attention-backend
or output mismatch must be resolved with a matched independent reference, not
by widening the exact-output criterion.

C3 wire attempt 2 physically parks 4,608 selected-state bytes and closes them,
but fails all eager-reference comparisons. Worker observation identifies SDPA,
versus the native eager configuration. Run a new, explicitly SDPA/cache-enabled
independent reference, retaining every original input/case and exact criterion.
The eager component result and failed cross-backend run remain separate evidence.

Incumbent model-engine attempt 1 cannot import torchvision: the host's custom
CPython 3.11.0 lacks `_lzma`. Package/extension smoke did not exercise that
dependency. Install a complete managed CPython 3.11.13 and the same frozen
packages in a second isolated environment; do not stub `_lzma`, patch the
incumbent, or modify Djinn's pinned environment.

Incumbent engine attempt 2 loaded Qwen and initialized LocalCPUBackend, but its
sampler warmup could not find `ninja`: invoking a venv Python by absolute path
does not put that environment's console scripts on PATH. The launcher now
prepends the selected executable's directory. The failed engine process group
was explicitly terminated after this diagnosed startup failure; no other GPU
process was touched. No sampler implementation was disabled or substituted.

C3 actor wire attempt 1 was refused by a port preflight after the previous run.
No live listener remained; the preflight now uses the actual listener's
SO_REUSEADDR policy to avoid classifying TIME_WAIT as a competing service.

For the known-in-advance C3 patch sweep, also run a one-request bundled actor.
It performs the same capture, explicit CPU park, unrelated forward, three
restores/patches and close, returning the same five reduced logit vectors.
Worker observations are included in its endpoint (and excluded between calls
in the stepwise arms); this small diagnostic overhead does not favor the actor.
No artificial external analyst decision is inserted to prohibit bundling.

Incumbent attempt 3 reached FlashInfer compilation but inherited the conda CUDA
compiler prefix, which lacks curand headers. The complete CUDA 12.9 toolkit is
already installed at `/usr/local/cuda-12.9`. Pin that toolkit and system GCC/G++
for the isolated incumbent process. No toolkit/driver replacement or sampler
disablement. Preserve the failed startup and terminate only its own process group.

Final C3 descriptive repetitions use fresh workers in the order Djinn, actor,
bundled actor, bundled actor, actor, Djinn, after the exploratory qualifications.
Each run includes all 16 cases. Do not treat the 16 cases as independent
hardware replicates or a ratio to within-run spread as statistical significance.
Final worker observations additionally inspect actual host/device tensor fields
before/after park; producer PASS flags are not the reducer's output oracle.

Incumbent attempt 4 stored/retrieved 1,280 prefix tokens, but the restored output
was unrelated to its correct cold output. This FAIL disqualifies that exact
legacy-connector configuration; it says nothing comparative about Djinn.
Next bounded controls: vLLM without a connector (cold, GPU hit, reset/recompute),
then LMCache's recommended external MP connector with the same prompt/engine,
including a GPU hit before reset/external restore. Do not replace the failed
capture or run a performance comparison with a broken restore path.

The no-connector control matches native tokens on cold, GPU-prefix-hit and
reset/recompute. MP attempt 1 matches cold/GPU-hit but immediately resetting
fails with 92 referenced blocks, before external restore. Its next attempt
waits at most 30 seconds for the documented reset precondition, recording every
reset outcome. This is readiness outside the request timer, not a manufactured
application idle interval or permission to clear the connector's cache.

MP attempt 2 passes all three cache modes after one transient reset refusal.
Add a fresh-engine restore while retaining the standalone CPU cache server;
matching output after a metadata reset alone should not rely on residual GPU
contents. This remains a one-prompt connector qualification, not a load campaign.

Cost audit: the first final Djinn repetition overlapped our LMCache CLI help
process on the host. There was no competing GPU process, but GPU-only census
cannot clear host interference, and the original rows lack absolute intervals
to exclude overlap with measured calls. Retain its correctness and report its
85.96-ms cost as exploratory, not an uncontaminated comparison. Do not infer
that this overlap explains the variation. Run one additional fixed six-run
sequence (D/A/B/B/A/D) with an exclusive host-performance lock, no concurrent
CLI imports/tests/builds, and recorded monotonic request intervals. All earlier
runs stay preserved; no run is removed just because its latency is unfavorable.
