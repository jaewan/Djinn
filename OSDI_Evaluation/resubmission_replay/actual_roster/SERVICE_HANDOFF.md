# R9-AI acquisition lane — CPU-tested, awaiting main GPU qualification

Owned changes: `service.py`, `test_service.py`, this handoff. No runtime,
historical adapter, manuscript, Git index, branch, or checkpoint changes.
No GPU execution, download, or environment install by this lane.

## Actual execution flow

The main guard freezes/validates the actual scope and supplies
`R9AI_GUARD=sha256(canonical scope)` with its selected cache root. The service
rechecks all payload hashes before and after acquisition. Each helper profile
load checks the immutable scope file, without hashing the weights inside a
request. Source files are copied, not merely named or hashed; before/after
source identities and a complete capture seal accompany every completed role.
The capture derives its source root from this checkout. It never requires
`OSDI_Paper`, and does not invent historical prompt or revision provenance.

G50 uses the unchanged `switching_compare.baseline.run_reference` (two ordinary
HF `generate` outputs per actual model), `run_baseline` (capable pinned-host
LRU), and the `switching_pilot` public worker/client (normal public turnover,
complete decoded replies, append-only copy ledger). Only profile-loading seams
and ports are scoped temporarily, and restored on error. No fixed 128-word
vocabulary, synthetic model identity, or 320-KiB ring reaches this adapter.
The inherited baseline's old “FP16 logits” prose is explicitly superseded by
the raw FP32 head output contract and measured dtype, not silent conversion.

The control scope performs **all-three-model setup followed by one Llama G50
request**. This is intentional and is not a single-checkpoint setup test.
The full scope preserves the predeclared twelve-request trace. No role derives
a latency ratio: native-worker and complete public-wire endpoints remain
different, and the copy observer is qualification instrumentation.

P128 has independent roles. The native role performs two ordinary full native
forwards per model. The public role registers each actual model, sends one full
forward through the normal GPU-free client, closes the actual session, observes
placement/cleanup, and retires the model before the next model. Exact complete
FP32 `[1,128,vocab]` outputs and decoded-response tensors are saved separately.
Only tensor kwargs travel on this wire: IDs, all-ones mask and positions0..127.
Cache/return-dict are verified true model defaults, not fictitious transmitted
booleans. A qualification-only root hook captures the actual CUDA kwargs and
resulting KV length/bytes; a close ACK is not used as its substitute.

## Files and commands

Main invokes the actual guard with this service command (do not bypass guard):

```text
python -B -m OSDI_Evaluation.resubmission_replay.actual_roster.service \
  ROLE --scope /absolute/frozen-scope.json --out /absolute/fresh-capture \
  --i-have-gpu-approval
```

Roles: `reference`, `baseline`, `public`, `p128-reference`, `p128-public`.
Worker/client modes are internal guarded children, never independent launches.
Main owns all GPU acquisition, queueing, resource decisions and verdicts.

G50 retains `reference.json` / `result.json`, tensor files, public
`worker_trace.json`, `copy_ledger.json`, and sender/tail records. P128 uses
`p128_reference.json`, `p128_result.json`, `p128_worker_contract.json`,
`p128_reference_<key>_<repeat>.pt`, `p128_public_<key>.pt`, full wire tensors,
the same copy ledger and worker trace, and post-serialization client memory.
Every role also stores `protocol.json`, `spec.json`, copied execution source,
`status.json`, `source_boundary.json`, and the complete capture `manifest.json`.

The independent reader, its tests and its handoff are excluded from the
producer's execution closure; they are not executed by acquisition. The reader
must preserve its own evaluation source when reducing the sealed capture. This
permits independent CPU review to overlap an already frozen native role.

## CPU evidence and remaining risks

The focused command below passed **78 tests** (19 new service, 59 inherited
baseline/public) with CUDA hidden, Python `-B`, importlib test loading and pytest
cache disabled. This is not a full suite or any GPU qualification.

```text
CUDA_VISIBLE_DEVICES='' python -B -m pytest -q -p no:cacheprovider \
  --import-mode=importlib \
  OSDI_Evaluation/resubmission_replay/actual_roster/test_service.py \
  OSDI_Evaluation/resubmission_replay/switching_compare/test_baseline.py \
  OSDI_Evaluation/resubmission_replay/switching_compare/test_public.py
```

Seven injected faults reach the actual P128 request driver's refusals: missing
wire reply, duplicate reply, truncated output, FP16 instead of raw FP32, wrong
returned owner, close error, and wrong observed ring geometry. Other tests cover
exact guard/cache binding, changed-scope rejection, scoped helper restoration,
tensor-only full inputs, model defaults, actual KV tensor geometry and source
closure. These mutations demonstrate the tested distinctions, not completeness.

Unqualified until main runs: actual model allocations and auxiliary buffers,
G50 complete native/public equality, ring turnover and observed budgets, actual
P128 kwargs/KV geometry, real GPU worker cleanup, and practical run time. A
failure must remain a failure; neither a fitted tolerance nor a favorable prompt
or scope replacement is provided. H100 and publication campaigns remain later
gates.
