# R9-AK service adapter handoff

Date: 2026-09-10. CPU-qualified producer adapter; no GPU evidence is asserted
by this handoff. Main owns launch, acceptance, source freeze and commits.

## Implementation boundary

`service.py` calls the existing R9-AJ switching `run`, child orchestration and
the R9-AD pilot's public client/worker. It does not reproduce any generation,
placement, LRU, retirement or reference/baseline loop. The fresh reference and
capable native baseline do not install the image extension.

Worker-only, process-local adapters:

- Wrap the cache's lifecycle methods without replacing their implementation.
  The first successful ordinary retirement of each selected model captures the
  already-created pinned parameter backing. After all three, install the fixed
  mode's provider and perform initial complete-image integrity checks. There is
  no extra forward or new parameter payload allocation.
- Count successful calls through the existing executor and check their selected
  model, resolved revision and exact `r9ab-ordinal-model` owner. This observation
  is checked against the original worker's independent forward count.
- Extend ordinary observer frames with image ownership. The original observer
  and copy-ledger delta transport remain unchanged. Metadata/integrity is added
  after its quiescent observation; the serialized client still waits. All image
  inventory, integrity and release operations hold the cache lock.
- Once all 12 generations and terminal retirements are observed, check complete
  image integrity again, then release only the experiment-owned detached tensor
  references. Retired model aliases can retain the storage until worker shutdown;
  zero experiment image views does not assert zero worker host memory.

Every process-local binding is restored on normal and exceptional exits. The
outer R9-AJ restoration scope also protects inherited startup/serialization
failure paths. The image sidecar records observed restoration, not an assumed
flag. Failed image preparation or request execution remains represented.

## Evidence additions

Each ordinary snapshot adds `retirement_images` with schema
`r9ak-worker-image-observation/1`. It contains the runtime provider inventory,
mode and provider identity, independent completed-forward count, the CPU storage
owner union, and start/end times. The final observation additionally records
pre-release inventory, final integrity and release results. The old snapshot's
`monotonic_ns` is not rewritten; the image extension's `end_ns` is the endpoint
including final integrity/release.

The owner union deduplicates actual storage identity across authoritative image
views, current CPU model parameters and auxiliary buffers. It includes hidden
host images of currently resident models. Any streamed registration/backing is
refused in this selected fully resident profile. Pinning must be actually
observed. Logical payload/storage data and RSS/high-water data remain different
measurements; the all-process pinned inventory remains unknown.

`retirement_images.json` contains service lifecycle events, raw runtime provider
selection events, initial/terminal integrity, final image inventories, release
weakref results and adapter restoration. The final union is explicitly labeled
`image_owner_lifetime: before_final_release`; it is not a claim that released
image views are still live afterward.

The client preserves each original EXECUTE_MODEL response body as `wire_NNN.wire`
at the existing post-close complete-output capture boundary. This is not another
decode loop or a transport change. `complete_decoded_response.raw_wire_receipt`
records body length, SHA256, response type and capture times; the independent
reader can decode actual bytes instead of trusting a twice-decoded `.pt` file.
`raw_response_capture.json` records every receipt, pending count and restoration.
No output byte is written to disk inside the response timer. The inherited G50
driver retains its small 12-response raw list; no large P128 output path is used.

Source capture includes new producer/protocol/image files, their focused tests,
the runtime closure, guard, work order and producer handoffs. It excludes the
independent reader, which captures itself separately.

## Focused validation

The service suite passed **26 CPU tests** using the pinned Python 3.11 virtualenv,
hidden CUDA, one thread, `-B`, importlib mode and no pytest cache. This is not a
full repository suite. Tests exercise equal setup calls and install order,
forward ownership/counting, image/model storage union and hidden resident images,
unpinned/GPU alias/streamed-storage refusals, terminal integrity/release order,
raw real-serializer body preservation, post-close capture, duplicate/missing
responses, serialization failure and adapter restoration after startup failure.

The first test attempt had four fixture failures because it invented an
`EXECUTE_MODEL_RESPONSE` enum. The actual response uses `EXECUTE_MODEL`; only
those test fixtures changed. The final real-CPU serializer roundtrip passed.
Before GPU execution, cross-review also caught a real setup deadlock in the
first adapter: it externally locked image capture/install, whose APIs acquire
the cache's non-reentrant lock themselves. The adapter now leaves those two
API calls self-locked and explicitly locks only inventory/integrity/release.
The setup tests use a non-reentrant lock and reject already-locked API entry.
Mock image pinning in service unit fixtures is not physical GPU/pinned-memory
evidence; the runtime agent's real CPU-storage tests cover storage lifetime, and
main's guarded A40 acquisition must establish actual pinned placement.

Run from the selected checkout with its explicit pinned interpreter:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -B -m pytest -q \
  -p no:cacheprovider --import-mode=importlib \
  OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement/test_service.py
```

Before GPU launch, main must freeze the complete producer and validate both
scopes plus the six-role experiment manifest. A guard-only or dry-run success
does not qualify output correctness, image reuse, retirement bytes or timing.
The planned A-B-B-A diagnostic is bounded causal evidence, not publication
statistics. Original R9-AJ captures and readers remain unchanged.
