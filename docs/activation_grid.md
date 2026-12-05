# Remote activation grids

A CPU notebook can submit independent residual-stream interventions to a Djinn GPU worker in one request. The worker keeps the donor activations, reuses the recipient layers below each intervention, and admits GPU work from other sessions between branches. The named `model-v1` worker must have `DJINN_V1_ACTIVATION_DIRECTIVES=1` and `DJINN_PATCH_GRID=1`. Its capabilities report includes `patch_grid`.

```python
import djinn
import torch
from transformers import AutoModelForCausalLM

await djinn.init_async(server_address=worker_address, auto_connect=True, intercept_huggingface=True)
model = AutoModelForCausalLM.from_pretrained("gpt2", revision=checkpoint_revision)
with djinn.session(session_id=session_id, epoch=0, phase="generic"):
    donors = djinn.capture_grid_donors(model, source_ids, [0, 3, 7], position=-1)
    plan = djinn.ActivationGrid(model, target_ids, [(donors[s], t) for s in donors for t in (2, 5, 9)])
    heatmap = plan.run()
    token_ids, probabilities = heatmap["token_ids"], heatmap["probabilities"]
    final_rows = plan.run("rows")
    complete_logits = plan.inspect(0)
djinn.close_session(session_id, epoch=0)
```

Supply unpadded CPU `torch.int64` token IDs of shape `[1, sequence]`. Inputs, donor IDs and their observed versions are fixed when the plan is constructed. A successful execution also binds subsequent inspections to the registered placement and numerical settings. A concurrent revision can finish while a running grid holds its private snapshot. A later read of a superseded named version raises an error. To revise, call `capture_grid_donors(..., [layer], position=position, replace=old_handle)` and construct a plan with the returned handle. Create a distinct donor name when the application needs to keep both versions available.

The ordinary `djinn.patch_activation(model, module, handle)` call also uses the handle's version. A successful forward checks the worker's read receipt. Keep the handle returned by a revision to patch with its new value. A plain hooked forward in an explicit epoch leaves the session's retained KV unchanged.

An open handle renews its owning model session during an idle notebook cell. Phase hints are optional. To release one donor, call `handle.close()` on its current version. An interrupted close can be retried with the same handle. Closing an older version raises a conflict and preserves the newer donor. Use `djinn.close_session(session_id, epoch=epoch)` to release all remaining state for that incarnation.

Dropping a Python handle stops that handle's lease renewal. Its worker allocation can persist while another handle keeps the same session alive. Explicit close frees the donor's backing. Each published model donor reserves one metadata entry until session cleanup so a delayed close cannot destroy a newly published donor with the same ID. These entries share the worker's replay budget (`DJINN_STATE_REPLAY_MAX_ENTRIES` and `DJINN_STATE_REPLAY_MAX_BYTES`, default 4,096 entries and 256 MiB). Exhaustion can refuse new captures while already accepted model donors remain individually releasable.

The qualified recipient is resident Hugging Face GPT-2 with Transformers 4.44.2, FP32 SDPA, unmodified evaluation modules, highest FP32 matmul precision and a single unpadded sequence. A branch replaces the residual output of a named block at the final token. The vocabulary head uses the full sequence shape. The display returns one int32 token and one FP32 probability per branch, using worker-host CPU softmax. A full inspection recomputes its branch and incurs the full output transfer. Request-local cuts and donor snapshots expire at completion. The worker bounds output size and accounts CPU readouts against its shared host budget. Each GPU turn obtains the same execution guard as ordinary model traffic.

### Joint preparation

When the source, recipient and intervention pairs are already known, prepare them in one request. The named worker advertises `joint_prepare` in its `patch_grid` capability. Equal input tokens on the registered model share one clean forward. Different input tokens use two. Returned donors are ordinary versioned session handles.

```python
with djinn.session(session_id=session_id, epoch=0, phase="generic"):
    donors, plan = djinn.prepare_activation_grid(
        model, source_ids, target_ids, [(0, 2), (3, 2), (7, 5)], position=-1
    )
    heatmap = plan.run()
    detail = plan.inspect(1)
    plan.release_preparation()
    rebuilt_detail = plan.inspect(1)
djinn.close_session(session_id, epoch=0)
```

Joint preparation charges the session for one private FP32 recipient residual per distinct target layer and one row per source layer. `plan.preparation_metrics` reports both byte counts and the number of clean forwards. Display and later inspections snapshot only the required layers and donor versions. The worker binds the cuts to the exact recipient tokens, layer list, model placement and numerical settings. Release is idempotent, retains the donors and lets later calls rebuild the recipient. Session close or expiry releases the entire bank. The preparation belongs to this live worker. A detached or imported cut without its original derivation is refused.

Each new call to `prepare_activation_grid` creates a fresh bank. If the reply was lost after publication, repeating the call can create a second bank. Closing the session reclaims both.

### Grouped compact display

Set `DJINN_PATCH_GRID_GROUPED_DISPLAY=1` on a named grid worker to enable the optional display strategy. Its `patch_grid` capability advertises `grouped_display`. Use the existing `plan.run("display")` call. The request releases the GPU guard after each intervention. Up to four independent last-position vectors share one full-shape vocabulary projection. Token IDs and FP32 probabilities retain their original order. Use `plan.last_metrics["head_groups"]` to see the number of grouped projections. An ordinary projection reports `None`.

The qualified configurations use a resident FP32 GPT-2 SDPA model on an NVIDIA A40 with PyTorch 2.8.0+cu128, Transformers 4.44.2, the stock contiguous, bias-free 50,257-token linear projection, and the study's numerical settings. The qualified (hidden width, prompt length) combinations are (768, 14), (768, 15), (1024, 28) and (1024, 46). Other geometries, a single intervention, and requests for rows or full inspection use the ordinary readout. The switch defaults to off.

The worker reserves one extra GPU tensor of shape `[1, prompt_length, hidden_width]` and host scratch for the additional vocabulary rows. If those reservations fail at preparation, it uses ordinary display for the request. Cancellation discards partial groups. Previously returned results and donor versions follow the existing grid contract.

### Giving ready notebook requests time to run

Set `DJINN_PATCH_GRID_RESPONSIVE=1` on a named grid worker to opt in. The worker advertises `responsive_display` and serves the existing `plan.run("display")` call. After a completed intervention and before starting the next, it releases the placement lease, branch workspace and GPU guard. It gives the event loop eight opportunities to run ready callbacks. A peer request can progress through frame decoding, admission and reply delivery during these turns. Each turn uses a zero-duration yield. Another session still needs to acquire the same GPU guard to execute.

The policy applies to multi-intervention display. It works independently of grouped projection and preserves each request's donor versions and branch order. `plan.last_metrics["ready_io_windows"]` counts the windows when used. Correctness relies on the existing per-intervention fence and private snapshots. A long individual intervention or a busy peer can still delay service. The switch defaults to off.
