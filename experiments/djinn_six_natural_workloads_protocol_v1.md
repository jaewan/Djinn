# Djinn six natural-workload study protocol v1

Status: prospectively frozen before acquisition, native execution, state
measurement, or any Djinn comparison in this study.

## Question and evidentiary scope

This purposive mechanism-diversity study asks whether six widely used upstream
PyTorch application lineages expose authentic repeated quiescent boundaries
with consequential evolving tensor state, whether the complete transition is
representable by Djinn's explicit state-program contract, and, only for
representable cases, whether Djinn improves state placement relative to a
semantics-matched network actor without changing results.

The study does not estimate prevalence.  Project popularity, upstream status,
and the plausibility of an intermittent or input-driven boundary are selection
inputs, not measured outcomes.  "Would benefit" is a prospective hypothesis,
not an inclusion result or a promised positive finding.

## Prospective selection

The sampling frame is the seven `deep` entries already named on 2026-07-31 in
`state_census/audit/manifests/mini_audit_v0.json`.  We exclude only
`cifar10_training`: its frozen tutorial is an ordinary uninterrupted training
loop and supplies no application-native wait for external input at the chosen
optimizer-step boundary.  The exact six selected entries are:

| ID | Pinned upstream commit | Boundary | Prospective state mechanism |
|---|---|---|---|
| `rnn_word_lm` | `pytorch/examples@acc295dc7b90714f1bf47f06004fc19a7fe235c4` | after each BPTT chunk and optimizer step | model, optimizer, RNG, recurrent hidden tuple |
| `emformer_online_asr` | `pytorch/audio@eaa9e4e4dd413dca1084116581dc84fad403db3b` | after each decoded audio chunk | model, decoder hypothesis, and streaming caches |
| `sd15_ddim` | `huggingface/diffusers@7685bffe89041496c2c0ae07ea933df1c80d1f43` | after each DDIM scheduler step | latent, scheduler, and RNG state |
| `dqn_cartpole` | `pytorch/tutorials@4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531` | after environment step, optimization, and target update | networks, optimizer, replay, RNG, and environment |
| `pyg_tgn` | `pyg-team/pytorch_geometric@cc678a392255a1467872f54582724b8dce434603` | after each temporal-event minibatch | temporal node memory, messages, and neighbor index |
| `botorch_closed_loop` | `meta-pytorch/botorch@db15bbc49e347bdf226a3f47db8c6d3a8506934d` | after each completed BO trial | observations, fitted GP, pending candidate, and QMC RNG |

No substitution is allowed because of an unfavorable state size, compatibility
result, or performance result.  A source, dependency, asset, license, or A40
capacity failure remains in the denominator as `reproduction_failed` with the
failing receipt.  The existing reserve policy applies only to the distinct
State Census mini-audit and is not invoked here.

## Acquisition freeze

Each source checkout must be clean and detached at the full commit above.
Record the remote URL, commit, recursive source-tree SHA-256, acquisition time,
and command.  Assets must be pinned by immutable revision where offered and
always by local SHA-256.  Network-fetched mutable URLs are never silently
accepted.  Run in a new study environment; do not modify the existing Djinn
environment.  Record Python, PyTorch, CUDA, driver, GPU UUID, installed wheel
names/versions/hashes, environment lock SHA-256, adapter SHA-256, and command.
Do not modify upstream source.

## Natural executions and fixed minimum work

Every reproduced workload must execute the pinned upstream implementation or
its public objects directly, not a hand-written mathematical proxy.  An adapter
may reduce dataset length, image resolution, model width, or iteration count
only as fixed below and must preserve the upstream transition and boundary.
All runs use seed `2026081501`, deterministic algorithms where supported, one
warm-up transition excluded from timings, then ten measured consecutive natural
boundaries.  An application with fewer than five valid boundaries is not
reproduced.

Frozen bounded configurations:

* `rnn_word_lm`: upstream LSTM `RNNModel`, two layers, 200 hidden and embedding
  units, dropout zero, sequence length 35, batch 20, SGD and the included corpus.
* `emformer_online_asr`: the pinned upstream streaming inference path and its
  published pretrained bundle, one pinned speech asset divided according to
  the bundle's declared segment and context lengths.
* `sd15_ddim`: Stable Diffusion v1.5, DDIM, 512x512, batch one, guidance 7.5,
  prompt `a photograph of an astronaut riding a horse`, ten scheduler steps;
  expose all ten end-of-step latent boundaries and decode the final latent.
* `dqn_cartpole`: pinned tutorial DQN and CartPole-v1, batch 128, gamma 0.99,
  epsilon and target-update formulas unchanged; warm the replay buffer until
  optimization begins, then measure ten environment-step boundaries.
* `pyg_tgn`: pinned `examples/tgn.py`, JODIE Wikipedia, batch 200, training-mode
  transition and optimizer unchanged; measure the first ten post-warm-up event
  minibatches without epoch reset.
* `botorch_closed_loop`: pinned BoTorch-only closed-loop tutorial, double
  precision, its default test problem and acquisition function, with the first
  ten completed sequential trials after initialization as boundaries.

If an upstream API at the pinned commit makes a literal fixed configuration
undefined, record `protocol_incompatible`; do not invent a replacement after
seeing state or performance.

## Complete-state census and oracle

At every boundary, enumerate unique accelerator storages reachable from model
parameters and buffers, optimizer state, application state, declared caches,
RNG state, and adapter-known non-tensor state.  Alias each storage once.  Record
logical tensor bytes separately from unique-storage allocated bytes.  Every
opaque or non-serializable component is `Unknown`, never dropped.

The native uninterrupted run is the reference.  A pause/serialize/restore run
must start from the same pre-boundary snapshot and consume the same subsequent
inputs.  Compare all user-visible outputs, final exported state, RNG state,
side effects, and alias/view signatures.  Floating outputs use the upstream
metric when one exists; otherwise require `torch.testing.assert_close` with
`rtol=1e-5, atol=1e-6`.  Integer, Boolean, token, identity, topology, and RNG
state comparisons are exact.  Non-finite values fail.

Five independent seeds are `2026081511` through `2026081515`.  The first is an
acceptance gate; the remaining four may run only if all six entries have an
honest terminal gate record (pass, protocol-incompatible, reproduction failure,
or unsupported contract) and every reproduced entry passes its native oracle.

## Djinn admission and comparison

A workload is admitted to a Djinn comparison only when its entire required
continuation at the boundary is tensor state, immutable registered Text,
explicitly retained scalar metadata, and reproducible RNG under the current
contract.  Hidden Python objects, opaque environment state, unsupported mutation,
external side effects, or an incomplete alias graph cause `unsupported_contract`.
No component may be omitted because it is inconvenient or small.

For admitted workloads compare, in deterministic block order:

1. resident GPU continuation;
2. Djinn phase-directed park/restore using the current explicit API; and
3. the existing competent server-local pinned-host network actor, extended only
   with the same upstream transition and complete application state.

All arms use one fresh worker generation, identical inputs and state, identical
ten-boundary chain, full-output oracle, and charged client-boundary plus
server-host/device traffic.  Fixed declared idle intervals are 0, 10, 100, and
1000 ms; they are deployment sensitivity points, not observations of natural
arrival frequency.  Arm order is a deterministic SHA-256 shuffle over study ID,
workload ID, block seed, and interval.

Primary correctness endpoint: zero oracle, version, ownership, isolation,
traffic-accounting, and artifact-integrity failures.  Any failure vetoes a value
claim for that cell.

Primary performance endpoint per workload/interval: paired median active time
and p95 resume-to-output latency across five blocks.  Report every cell and its
paired bootstrap 95% interval.  A differentiated Djinn advantage requires both
strictly lower median active time and strictly lower total charged tensor bytes
than the matched actor in all five blocks, plus no worse p95 resume latency than
the resident arm by more than 10%.  This deliberately stringent rule may yield
no wins.

## Benefit and stopping rules

Report the following separately; never collapse them into one success rate:

1. reproduced with a complete native oracle;
2. structural opportunity: at least 1 MiB of required mutable accelerator
   storage survives at least five boundaries;
3. current-contract tractability;
4. correct Djinn execution; and
5. differentiated performance advantage under the exact frozen deployment cell.

Stop a workload before comparative measurement on native-oracle failure,
non-finite output, incomplete state enumeration, unsupported contract, asset
ambiguity, or capacity failure.  Preserve the negative receipt.  Do not tune
sizes, prompts, batch sizes, boundaries, thresholds, or idle intervals after
any comparative outcome.

## Artifact requirements

Use a fresh never-reused artifact directory.  Seal raw stdout/stderr, source and
asset manifests, environment lock, adapter, commands, GPU/process snapshots,
per-boundary inventories, oracle receipts, randomized orders, raw trials, and
analysis output with a canonical file-set SHA-256 manifest.  Analysis must reject
missing, duplicate, unexpected, stale-commit, stale-environment, or non-finite
records.  An interrupted or partial directory remains non-authoritative.

The result memo must distinguish observation (O), derivation (D), interpretation
(I), and hypothesis (H).  It may support claims only about these six pinned,
bounded applications on the named A40.  It cannot establish general PyTorch
transparency, population prevalence, production arrival distributions, capacity,
GPU economics, durable recovery, or exactly-once external effects.
