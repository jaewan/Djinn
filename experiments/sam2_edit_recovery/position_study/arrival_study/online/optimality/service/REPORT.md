# Deadline scheduling and prepared generations in the Djinn SAM service

The Djinn SAM service now orders explicitly submitted workflows by their deadlines, enforces a reload barrier under memory pressure, and can load a replacement predictor before its activation. Two independent TCP clients receive streamed replies as soon as each action returns. Every edit and track still passes the registered Djinn transition, revision and replay checks. [Service queue](../../../../../workflow_service.py) · [Predictor lifetime](../../../../../predictor_generations.py) · [Service entry point](../../../../../serve.py)

**At a 1,050 MiB cap, deadline dispatch with a prepared predictor delivered both correct tracks within 1,500 ms in all six trials.** Cold deadline dispatch reached 4/6 and cold FIFO reached 2/6. The clients ran in a separate CPU-only process. At 860 MiB, all requests completed correctly under conservative admission, while all three modes missed the joint deadline in all six trials. [Final graded results](delivery_summary.json) · [Raw client and service receipts](delivery)

| GPU allocator cap | Djinn mode | Both tracks on time | Median slower-user latency | Maximum reserved |
|---|---|---:|---:|---:|
| 1,050 MiB | Cold FIFO | 2/6 | 1,836 ms | 956 MiB |
| 1,050 MiB | Cold workflow deadline | 4/6 | 1,445 ms | 956 MiB |
| 1,050 MiB | Prepared workflow deadline | **6/6** | **958 ms** | 956 MiB |
| 860 MiB | Cold FIFO | 0/6 | 2,206 ms | 750 MiB |
| 860 MiB | Cold workflow deadline | 0/6 | 2,073 ms | 750 MiB |
| 860 MiB | Workflow deadline with advance notice, preparation deferred | 0/6 | 2,168 ms | 750 MiB |

The six successful preparations took **437–543 ms**, median **525 ms**, before the timed releases. In the near-simultaneous cases, preparation brought the slower user's time from 1,817 and 1,815 ms under cold deadline dispatch to 1,276 and 1,330 ms. The baseline already met both long-idle deadlines. On the short-idle pair, deadline ordering alone turned two misses into two hits. All 38 final workers, including the two additional controls, completed both workflows with matching masks and zero allocator OOMs.

The two additional near-simultaneous controls disabled delivery protection while keeping the clients in a separate process and the predictor prepared. They also met both deadlines (2/2). Worker track completion to Bob's verified receipt took 25–28 ms with protection and 23–24 ms without it in these particular runs. The final data support the benefits of deadline ordering and advance preparation. They establish no additional deadline wins from the delivery safeguard on the separated-client traces. The 6/6 result attains the maximum possible count on this tested cap and workload. Minimum achievable latency and production tail behavior remain open.

## Running the service

From the study worktree, start the resident SAM service on its assigned local port with the qualified GPU and memory configuration.

```bash
e=experiments/sam2_edit_recovery
env PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python -B "$e/serve.py" --arm djinn --scheduled-workflows --device cuda:0 --allocator-mib 1050 \
    --inputs "$e/results/qualified_resident/inputs" --events /tmp/sam-events.jsonl --ready /tmp/sam-ready.json
```

Read the port and worker incarnation from the ready file. The opt-in mode enables the qualified model-position omission and host-backed checkpoints. A client can send the ordinary single-request envelope, or submit one newline-delimited JSON object with `op="workflow"` and a `steps` array of one to eight ordinary envelopes for the same session. Each inner envelope carries its own operation, attempt identity, incarnation, epoch, revision, payload and digest. The server streams one ordinary JSON reply per executed step and ends the stream on the first error or after the last success. Submitting the array authorizes all those steps. Disconnecting a reader does not cancel execution. Clients needing to decide after seeing a preview should send the next workflow after that decision. An ordinary single-request submission has only its own arrival time available to the scheduler.

The scheduler is nonpreemptive. For equal relative deadlines it serves the earliest submitted ready workflow. It preserves submission order within a session and allows completed-workflow closes to yield for up to one study deadline (1.5 s) before regaining ordinary priority. A revocation bypasses the queue so it can fence an in-flight transition. The bounded queue accepts up to 64 outstanding submissions. The tight-cap barrier allows a pinned session's retries, edits and close to make progress while a new open waits.

## Preparing a replacement

The existing trusted process that owns the server supplies the predictor factory. The following calls belong in that process. The client listener accepts application workflows. Loading a replacement remains an administrative operation.

```python
# An authorized notice identifies the exact replacement model and position bank.
ticket = server.workflows.prepare(load_generation)

# At the actual change, issue the barrier and then release the incoming workflow.
if ticket is None:
    published = server.workflows.request_reload(factory=load_generation)
else:
    published = server.workflows.request_reload(prepared=ticket)
# Hand this ticket to the incoming workflow before it submits its open.
open_request["activation_ticket"] = published.ticket
# The control plane can use published.result() to observe publication or failure.
```

Preparation is synchronous and returns a scope after the new predictor's device work has fenced. It leaves the current generation visible to opens. A live session retains its original predictor after publication. Discard an unused prepared scope with `worker.generations.finish_preparation(ticket, publish=False)`. A stale scope or a third live generation is refused. Every open that requires a rollout carries its activation ticket as a top-level envelope field. A failed factory leaves the current predictor intact, and the required open fails even if it arrives after the failed reload. An older ticket can replay its original open while that session retains the exact scope. A fresh open with a superseded ticket is refused.

The service permits preparation only when the queue and worker are idle, resident SAM state is configured, expandable segments are present, and the configured cap is at least the previously qualified 1,000 MiB. Below that envelope it returns `None` without invoking the factory and waits for the old sessions to release their leases before the requested reload. A user arriving while an already started preparation is running can still wait for it. Advance preparation requires an actual model-change notice and sufficient idle time. The thresholds are specific to the qualified SAM configuration.

## A40 comparison

The experiment crosses three constructed arrival patterns, two caps, three modes and two counterbalanced blocks on one A40. Both clients use the same streamed workflow interface in all arms. The FIFO control orders ready requests by their individual ready time. The deadline arms use workflow arrival time. All arms use host-backed Djinn checkpoints, expandable segments and the same model, placement, clips and independently checked masks. Every cap uses the same conservative admission rule, including the FIFO control. The metric is delivery of both verified tracks within 1,500 ms of their respective releases.

The advance-notice arm supplies its authorized model change and runs preparation before either timed workflow is released. The release clock starts after preparation, with a 50 ms client-start margin in every arm. Preparation time is reported separately. A model-change notice received only with Bob's request corresponds to the cold arm. All steps in the submitted workflows are known when that client submits. No service rule receives future release times. The experiment covers the opt-in SAM service over loopback and two runs per timing/cap/mode.

### Why delivery participates in scheduling

In the initial 36-process comparison at commit `91d5a95`, the timed TCP clients lived in the worker's Python process. At 1,050 MiB, FIFO/cold met both deadlines in 2/6, deadline/cold in 4/6, and deadline/prepared in 5/6. In the miss with preparation, Bob's track returned from the worker at 1,493 ms. Alice's 97 ms close immediately followed. The client finished verifying Bob at 1,590 ms, beyond his 1,514 ms absolute deadline. The overlap motivated testing socket handoff before retirement. The trace cannot attribute every millisecond to Python garbage collection. [First campaign](summary.json) · [Missed delivery](campaign/resuming-1050-2-edf_prepared.json)

The final worker marks a successful streamed track pending before waking its writer. Other useful work can proceed. A close, a reload that can collect retired state, and an idle prewarm take the pending write into account. A successful socket write or disconnect releases the reservation. A stalled writer gets at most one study deadline of protection per track, with aging for waiting cleanup. Completion of a socket write means the bytes reached the local socket stack. The reported deadline still ends at client mask verification. The scheduler never waits for an untrusted client acknowledgment. [Dispatch and handoff](../../../../../workflow_service.py)

The final experiment runs both TCP clients in a separate GPU-free process so that service garbage collection cannot suspend their interpreter. A control with delivery protection disabled repeats the two near-simultaneous prepared traces, in addition to the 36 matched workers. The program that owns the service receives the reload signal at Bob's release and authorizes the change before his open. Each independent transfer/compute step retains its original request identity. Alice's pinned generation, Bob's replacement, every returned mask, request order and allocator counts are checked. [CPU-only clients](clients.py) · [A40 runner](benchmark_service.py) · [Independent grader](grade.py)

## Verification and reproduction

From this directory run the following commands with the pinned SAM assets available in the handoff workspace.

```bash
out=$(mktemp -d)
export PYTHONPATH="$(git rev-parse --show-toplevel)"
bash run.sh "$out/delivery"
python -B grade.py --delivery "$out/delivery" > "$out/summary.json"
flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
    python -B qualify_service.py "$out/qualification.json"
```

The scheduled CLI received a deliberately lost correction reply. Replaying the same attempt yielded the original verified mask, and the service trace recorded exactly one correction commit. A subsequent streamed track matched both reference frames. The 176 targeted regression tests cover deadline ordering, delivery timeouts and disconnects, reload failure, private preparation and cancellation, and the existing transition, storage and receipt paths. The existing resident and offloaded A40 qualification also passed 2,388 native and 2,394 Djinn checks per placement after the server integration. [Scheduled CLI qualification](delivery_qualification.json) · [Compatibility qualification](legacy_qualification.json) · [Tests](../../../../../../../tests/test_sam2_edit_recovery_workers.py)

The earlier 36 processes used commit `91d5a95`. The final experiment used `2147356`. The source hashes recorded by the workers match those commits. The earlier allocator, checkpoint and analytical scheduling summaries were regraded without changing their results.

## Switching two live sessions through one predictor slot

Add `--single-predictor-slot` to the scheduled Djinn service with resident SAM state, expandable CUDA allocator segments, and a cap of at least 860 MiB. This mode reserves one eager CUDA predictor. Up to two logical weight generations have private, immutable copies in pinned host memory. Each session binds its exact generation. The scheduler holds the physical execution guard from before activation through the checked transition. The old session remains open while another generation uses the physical predictor.

Use the trusted administrator API to stage a same-architecture CPU state dict and publish it. Use the ticket returned by publication to bind the new client's open. Preparing a weight image leaves the published generation unchanged. The administrator keeps the input weights stable for the duration of staging.

```python
weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model"]
scope = worker.generations.stage_slot_weights(weights)
activation = server.workflows.request_reload(prepared=scope)
# Put activation.ticket in the dependent open's top-level activation_ticket field.
```

Layout and model checks require the qualified eager SAM 2.1 Tiny predictor, the exact parameter and buffer schema, and independent generation identities for the checkpointed position references. The single module retains its deterministic position grids across weight changes. The switch crosses a device fence before overwriting weights and fences the complete upload before serving inference. A known partial upload requires rewriting every parameter before another use. Unknown completion quarantines the slot and retains any pinned in-flight source. This path uses a single process and a per-process PyTorch allocator cap. [Generation implementation](../../../../../predictor_generations.py) · [Slot fault regressions](../../../../../../../tests/test_sam_generation_slot_fences.py)

Edits and tracks reserve capacity in a separate terminal reply ledger before committing. At close, GPU state and the generation lease can be released independently of replay. The same authorized attempt can retrieve its exact reply for 60 seconds from commit. The replay uses the original worker incarnation and session epoch. The default process budget is 4,096 entries and 256 MiB of conservatively charged reply bytes. A full reply ledger can refuse a new mutation while close remains available. [Receipt implementation](../../../../../terminal_replay.py) · [Lost track reply after terminal close](../generalization/qualification/terminal.json)

### Real A40 qualification

The original published checkpoint and a separate deterministically changed-weight checkpoint serve as the two generations. The second image changes the SAM mask-head biases. It is a mechanism fixture. Every scored mask distinguishes the two weight images. Independently loaded upstream predictors supply the full-resolution references. The A→B→A experiment keeps Alice and Bob live under the 860 MiB cap. Djinn, matched native, and the injected partial-upload case each matched seven full-resolution logit hashes and all masks. In the injected case the CUDA copy was issued before the injected failure. The offer did not commit. Reissuing it after a complete restore committed exactly once.

| Mechanism check at 860 MiB | Peak allocated | Peak reserved | Allocator OOMs |
|---|---:|---:|---:|
| Djinn A→B→A | 626.8 MiB | 662 MiB | 0 |
| Native A→B→A | 669.3 MiB | 704 MiB | 0 |
| Djinn with interrupted upload and recovery | 626.8 MiB | 662 MiB | 0 |

The second application check used Llama-3-8B at 19.5 and 24 GiB. Its existing production KV lease, pool, and reservation path passed actual held, departed, exclusive, and last-owner-close-during-borrow cases. All six verified next-token turns reproduced the full-logit reference. The witness tests shared physical ownership and capacity accounting. Its generated pressure cases do not measure joint deadline performance. [SAM raw qualification](../generalization/qualification) · [Llama qualification](../../../../../../llama_phase_placement/README.md)

### Matched deadline comparison

A separate-process TCP client verified each track under a 1,500 ms deadline from its own release. The 52 fresh workers used the distinct weight images and the same arrival patterns. The independent grader checked all offers, both model bindings, switches, revisions, masks, and the allocator budget. All workers completed every required offer without allocator OOMs.

| Cap | Worker | Mode | Both on time | Median slower-user latency | Peak reserved GPU memory |
|---|---|---|---:|---:|---:|
| 860 MiB | Djinn | Drain, cold load | 0/6 | 2,260 ms | 750 MiB |
| 860 MiB | Djinn | Prepared single slot | 6/6 | 1,038 ms | 662 MiB |
| 860 MiB | Native | Drain, cold load | 3/6 | 1,412 ms | 750 MiB |
| 860 MiB | Native | Prepared single slot | 6/6 | 253 ms | 704 MiB |
| 1,050 MiB | Djinn | Prepared, two resident predictors | 6/6 | 1,163 ms | 956 MiB |
| 1,050 MiB | Djinn | Prepared single slot | 6/6 | 1,076 ms | 662 MiB |
| 1,050 MiB | Native | Prepared, two resident predictors | 6/6 | 255 ms | 1,018 MiB |
| 1,050 MiB | Native | Prepared single slot | 6/6 | 259 ms | 704 MiB |

At 860 MiB, slot preparation used **297.3 MiB of pinned host weights** across the two generations. Djinn staged the new weights in a median 191 ms before the timed requests. Its ten timed GPU switches took a median **8.6 ms**, with a maximum of **15.6 ms**. Median worker peak RSS was 2,409 MiB with preparation and 2,157 MiB with the drain control. Under zero notice in the near-simultaneous case, Djinn met both deadlines in **1/2** and native **2/2**. Djinn spent a median **366 ms** on the cold staging interval, which includes loading and time spent waiting for exclusive access. That interval was far larger than the GPU switch. At 1,050 MiB, both Djinn modes made every deadline. The paired median slower-user latency change was +16.9 ms for the single slot, even though its overall median was lower. The two-sample cold control measures those specific arrivals. A production tail claim would require a larger independent sample. [All 52 receipts](../generalization/campaign) · [Independent score](../generalization/slot_summary.json)

### Correction latency after residency switching

The separate warmed correction profile used one resident generation and ten fresh sessions per arm in one process, with five traced and five untraced requests. Both arms returned the same independently verified mask at 860 MiB. Median untraced RPC time was **207.6 ms for Djinn and 28.7 ms for native**. Djinn spent a median **168.8 ms** reading, validating, restoring, rebuilding, staging, and committing its continuation. The predictor’s device-stream interval in the same Djinn profile was about **5 ms**. The profile separates copies and validation by code span. It leaves disk load, physical generation switches, and impacts of concurrent clients outside the timed correction. [Profile runner](../generalization/profile_correction.py) · [Djinn samples](../generalization/profile_djinn.json) · [Native samples](../generalization/profile_native.json)

### Isolated frame-reference ablation

A separate experiment at commit `bc99a99` retained each session’s immutable normalized frames on the A40 and cloned them privately for an executing request. Median correction RPC times fell from 206.6 to 83.7 ms and from 211.4 to 89.3 ms in two reversed process pairs. Corrections moved 24 MiB less in each PCIe direction. The qualification with two live sessions matched all seven full-logit references and reserved 742 MiB, compared with 662 MiB for the full representation. The scoped reference passed alias, mutation, wrong-token, failed-open, revocation, and terminal replay checks. The experiment uses a separate fresh-process harness. The opt-in serving path above uses the full host continuation.

### Reproduce the distinct-generation experiments

Run from the worktree. The model fixture is generated into a private directory from the pinned upstream checkpoint. The original and variant are independently executed on the same A40. The optional SAM CUDA postprocessing extension was unavailable for both workers and references.

```bash
e=experiments/sam2_edit_recovery/position_study/arrival_study/online/optimality/generalization
out=$(mktemp -d)
export PYTHONPATH="$PWD" DJINN_IMPORT_MODE=managed TQDM_DISABLE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
    python -B "$e/slot_oracles.py" "$out/images"
bash "$e/run_slot.sh" "$out/images" "$out/campaign"
python -B "$e/grade_slots.py" "$out/campaign" "$out/images/oracle.json" > "$out/summary.json"
```
