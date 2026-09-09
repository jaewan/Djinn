# Guarded-capsule safety result v1

Status: **BOUNDED SAFETY GATE PASS; DEPLOYMENT CLAIM NOT AUTHORIZED**

Protocol: `asplos_guarded_capsule_safety_protocol_v1.md`, frozen at commit
`8792a5f` with SHA-256
`95f404e7a75aff8cf7d42aaa87948bd1a89432c972d2c4b06f91a15811ac7b37`.
Implementation: commit `8d7cc0e`.

## Result

The prospectively frozen bounded safety slice passes.

- RPC rejects absent/empty request identity before execution or retry.
- A partial tensor view cannot silently upload unrelated backing-storage bytes;
  whole-storage upload requires an explicit client decision that the server
  independently checks. A submitted complete contiguous base authorizes the
  storage without an override.
- Active connections have a nonblocking bound and read deadline. Validated raw
  input bytes reserve a global quota before tensor materialization/CUDA upload;
  concurrent reservations and all exits are planted.
- Mutable and compiled capsules bound replay entries and unique replay-output
  storage bytes. Capacity refusal happens before state/version/certificate/slot
  publication and existing retained requests remain replayable.
- Mutable persistent state binds its key set, logical alias/view topology and
  per-slot physical storage authority. Key addition/deletion, re-aliasing and a
  fresh same-shape/same-layout storage replacement all refuse without
  publication.
- Parameter gradients are explicitly outside logical state. After a successful
  slot flip, the inactive private module's gradients are released while the
  active slot retains the just-computed ephemeral gradients.

## Verification

All commands used the matched PyTorch 2.8 environment and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`.

- focused capsule/RPC/red-team/word-LM non-GPU: 44 passed, 3 deselected;
- broad non-GPU repository suite: 1,702 passed, 1 skipped, 35 deselected,
  4 strict xfailed; and
- full GPU-marked suite under shared host-performance plus exclusive gpu0
  locks: 34 passed, 1 skipped, 1,707 deselected.

No test failure remains. Warnings were the existing pynvml deprecation and
transformers tokenization warning.

## Interpretation and remaining limits

This closes the named resource-safety defects only for the research transport
and in-process capsule contract. The current JSON/base64 frame is monolithic:
host memory is bounded by `MAX_FRAME_BYTES * max_active_connections`, but raw
input quota cannot be reserved until that frame has already been received and
decoded. The prospectively frozen binary transport is responsible for moving
admission ahead of raw payload reception.

The result does not close:

- authentication, authorization or TLS;
- raw module/persistent-state reader leases;
- arbitrary non-default CUDA streams after an exception;
- cross-capsule default-generator isolation;
- restart-durable replay or state;
- receipt acknowledgement/reclamation beyond refusing new work at capacity;
- server-output whole-storage disclosure across tenant boundaries; or
- physical-network efficiency.

No paper prose may describe this result as production hardening or a general
remote-GPU security boundary.
