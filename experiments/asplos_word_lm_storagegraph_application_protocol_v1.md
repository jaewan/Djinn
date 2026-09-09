# Word-LM StorageGraph application protocol v1

Status: prospective application protocol. Frozen before implementing the
StorageGraph word-LM transition or measuring any application timing.

## Selection and question

Use `rnn_word_lm` from the already frozen G4 population, pinned to
`pytorch/examples@acc295dc7b90714f1bf47f06004fc19a7fe235c4`. It is selected
before this mechanism result because it is the project's established real
training workload and the hardest storage case: the model parameters and
recurrent hidden state are mutable, backward is consequential, and the LSTM
contains nontrivial parameter topology. It is intentionally a dense-write
control, not a workload chosen for sparse write locality.

Question: does storage-native transactional publication reduce the complete
remote training-step boundary, while reproducing the pinned word-LM update, or
does hashing/publishing dense mutable state erase the P2 mechanism benefit?

## Transition

The worker owns the upstream two-layer LSTM architecture, fixed training batch,
criterion and hyperparameters. Authoritative Data contains every named
parameter, recurrent hidden/cell state, data and target. A registered captured
ATen graph performs functional forward, loss, autograd gradient construction,
the same norm-clipped SGD rule, and in-place publication into parameters and
hidden state. Data and target must be detected read-only. Gradients and
intermediates are Stack and may not become persistent state.

Compare:

- native resident PyTorch executing the same mathematical transition;
- canonical Djinn publication; and
- optimized storage-native Djinn publication with CPU authority.

Registration, model/dataset construction, seed, first use, final materialization
and cleanup are outside the measured step. The end-to-end boundary includes
client request, worker staging, forward/backward/update, publication, receipt and
the scalar loss reply.

## Correctness and plants

Across at least three consecutive steps, both Djinn arms must match the native
loss and every parameter/hidden tensor at `rtol=1e-5, atol=1e-6`; preserve the
native alias partition, strides and offsets; increment every written storage
once per step; keep data/target versions unchanged; persist no gradient; return
no parameter/hidden tensor payload; replay an acknowledged-lost step once; and
remain failure-atomic under a planted post-mutation error. The observed runtime
write closure must equal the captured closure.

Any failure makes performance `INDETERMINATE_CORRECTNESS`. An inability to
capture backward is `REFUSED_COVERAGE`, never grounds for replacing the workload.

## Performance

On the A40 run five fresh process repetitions, seeds 20260860--20260864. Each
contains two arm-specific warmups and ten randomized paired canonical versus
storage-native training boundaries from byte-identical post-construction state.
Preserve raw boundaries, loss, phase telemetry, staged/hashed bytes, framed
request/reply bytes, environment and final correctness. The process run is the
replication unit.

## Frozen interpretation

`APPLICATION_BENEFIT` requires correctness, a median of run-level complete
boundary reductions >=10%, and at least four of five positive runs.
`MECHANISM_ONLY` applies when storage-native improves the complete boundary but
the median reduction is below 10%.
`NO_APPLICATION_BENEFIT` applies when the median boundary reduction is <=0.

This one workload cannot establish broad deployment prevalence, natural idle,
physical-network benefit, or superiority to the direct-storage Ray baseline.
The equal-information P2 result remains the substitute test. A positive result
shows end-to-end benefit inside Djinn on a preselected real training workload;
a negative result narrows storage-native value to sparse-write graphs.
