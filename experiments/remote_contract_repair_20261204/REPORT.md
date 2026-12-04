# Remote contract repair and bounded handoff: development results

The runtime repairs passed their CPU regressions and the paired A40 feature
qualification. The gated handoff prototype met the development scheduling
criterion: Djinn recovered ten joint episodes on three cold documents without
a new cold-opener deadline miss. Native PyTorch recovered the same ten
episodes on the same offers. This is development evidence, not a tail-latency
preservation claim or a production deployment.

## Repairs and qualification

The qualified branch fences exact reads against the held worker epoch, owner,
and live version; validates vocabulary logits and compact writes; discovers
shared backing groups once per resident snapshot and parks a complete eligible
group only when needed; and gathers requested choice scores on the producing
GPU stream. Committed opens also negotiate a replayable version-only receipt.
These changes are in the `work/remote-contract-repair-20261204` worktree. The
optional prototype is isolated on `work/exact-prefill-handoff-20261204`.
The later `asplos-resubmission` integration includes both while keeping the
prototype opt-in; the recorded measurements still refer to those worktrees.

With CUDA hidden, the runtime contract roster passed **1,693 tests**, with 44
skipped. The matched-dispatch controls passed 5 tests. The prototype's full
roster also passed 1,693 tests with 44 skipped, and its focused handoff,
cancellation, and completion-safety suite passed 55 tests.

The A40 measurements used the pinned FP16 Llama-3-8B snapshot, the separate
`a401` CPU client, a 24 GiB envelope, a 1 GiB safety reserve, and development
inputs only. All 43 questions matched the frozen isolated four-score and
selected-token oracle in each of four modes; 43 genuine 256-token appends
matched their isolated references and stale reads were rejected. Median
four-choice logits copied from GPU to host fell from **513,024 to 16 bytes**
(99.9969%); answer-response wire bytes fell from **514,457 to 1,300**
(99.7473%).

The placement witness recorded an actual skipped park with an active co-owner,
an independent peer, the exact read, and the protected writer's full append.
In a separate witness, five idle shared owners yielded enough memory to admit
the 6,904,414,208-byte entrant; all five subsequently returned, read their
exact version, and completed a matching **three-token** append. The original
trace did not record actual KV sequence lengths, so it cannot establish the
length change; its recorded allocation sizes must not be used as a proxy. The
separate active-writer control used a 256-token append.

On the repaired branch, a fresh separately metered witness observed the actual
sequence lengths: each of the five returned owners advanced from 2,048 to 2,051
tokens. All five outputs matched the isolated reference and all sessions
closed. This new witness is distinct from the historical development replay;
its [receipts and score](../sosp27_notebook_capacity/qualification-witness/witness-score.json)
and [36.55-second GPU ledger](../sosp27_notebook_capacity/qualification-witness/gpu-time.jsonl)
are charged to the new development allowance.

| 12-episode placement replay | D2H KV bytes | H2D KV bytes | Timely opens | Timely answers | Joint episodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 GiB baseline | 31,573,016,576 | 22,164,275,200 | 60/60 | 28/60 | 0/12 |
| 24 GiB retain | 17,863,409,664 | 17,863,409,664 | 60/60 | 38/60 | 0/12 |
| Full-card baseline | 0 | 0 | 60/60 | 48/60 | 0/12 |
| Full-card retain | 0 | 0 | 60/60 | 48/60 | 0/12 |

Total 24 GiB KV traffic through drain fell **33.52%**. The paired full-output
digests matched, every session closed, and there were zero capacity refusals in
these runs. Twelve paired peer, resident-chat, and writer guard cases also
passed their exact checks. Their descriptive bootstrap estimates do not
establish the prespecified 10% upper bound for tail preservation.

The initial retain replay increased traffic and was superseded after a fix that
defers group parking while the GPU guard is occupied. This change affects the
retain path; the baseline arm has retain disabled. An initial witness had an
observer logging error and is excluded. Both attempts remain in the ledger.

## Queue location and prototype

All four matched serial/concurrent baseline arms finished **1/12** joint
episodes. Djinn concurrent submission produced 13 strict worker-side
collisions, in 11 episodes and on all three cold documents, where a read
arrived with enough measured service time but missed while a cold prefill was
occupying the GPU. The native concurrent run had 13 host worker-interval
collisions; it lacks the device-event duration needed for the stricter Djinn
classification. The 35 ms dispatch rule, actual public prefixes and private
suffixes, receipt replay, and frozen offers were matched. Detailed trace writes
and verification hashing were outside timed service; client and worker clocks
were not subtracted directly.

The opt-in prototype permits at most one exact-version resident reader at a
fenced Llama layer boundary. It keeps the opener's physical guard and checks
live ownership, opener slack, and available memory before lending. Calibration
covered the 49- and 178-token suffix extremes and the longest 6,869-token
resident prefix. It used a 512 MiB reader allowance plus measured per-layer KV
scratch; the largest observed reader allocated peak was 131.29 MiB. Four- and
two-layer intervals had a Djinn read take 194.53 ms and 187.41 ms respectively,
so neither met the 179 ms budget. The frozen one-layer interval completed the
three Djinn cases in 111.18–155.63 ms and the three native cases in
102.25–146.95 ms. Owner-alone controls met the 2.5824 s deadline.

| Concurrent matched offers | Joint baseline | Joint handoff | Timely opens | Timely answers | New cold-opener misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Djinn | 1/12 | 11/12 | 60/60 | 59/60 | 0 |
| Native PyTorch | 1/12 | 11/12 | 60/60 | 59/60 | 0 |

All 43 development questions appeared in these offers. Each backend made 12
successful loans, and the ten newly joint episodes each contained a loan.
The strict baseline collision and matching loan link the Djinn recoveries to
three distinct cold documents. The grant control recorded the opener's and an
independent writer's grants at the cut and immediately before resume; both
were unchanged. The writer then completed a 256-token append whose full output
digest matched an isolated reference. Every offered reader returned the
expected token and version and every required close succeeded.

One earlier prototype replay is excluded from scoring. Its writer control
compared grant byte estimates before a queued renewal had settled and failed
the equality assertion; the grant remained present and covered 256 tokens.
The corrected control explicitly settled the renewal before the baseline,
then recorded both sides of the actual loan as described above. Its time is
charged. Tight-memory refusal, cancellation, and failed-completion quarantine
controls are CPU simulations, not live A40 fault injection. The calibration
tests three boundary shapes rather than every possible borrowed question;
the 12 episodes are not a held-out validation set.

## Evidence and budget

The shared [GPU ledger](results/gpu-time.jsonl) charges startup, unsuccessful
attempts, and teardown: **2,619.77 seconds (43.66 minutes)** total, comprising
1,416.33 feature seconds, 652.82 dispatch seconds, and 550.63 prototype
seconds. No GPU compute owner remained after teardown.

The reproducible CPU outputs are [feature and dispatch scores](results/score.json),
[paired baseline timelines](results/paired-timelines.json),
[frozen handoff selection](results/handoff-selection.json),
[handoff scores](results/handoff-score.json), and
[handoff paired timelines](results/handoff-paired-timelines.json). The scorer
checks frozen input and retained source-object hashes; see [README](README.md)
for commands and the isolated prototype worktree. The committed
[evidence archive](evidence-development.tar.gz) retains those results and raw
receipts; after extraction to a separate directory, both CPU scores and both
paired timeline files reproduced byte-for-byte.
