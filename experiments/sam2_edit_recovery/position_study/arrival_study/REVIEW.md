# Allocator sensitivity and host-backed SAM checkpoints on the A40

A tuned native worker completed both users’ tracks while Alice stayed live across reload. Djinn also completed that schedule after moving its committed checkpoint to host RAM and enabling PyTorch expandable segments. Checkpoint placement recovers capacity for Djinn. The native result rules out a framework-exclusive timing advantage on this workload.

The [online admission follow-up](online/REPORT.md) compares a ready-queue signal, a capacity-only policy and fixed admission decisions under matched deadline workloads.

## What changed the scheduling result

Both users completed their tracks in the following number of early-arrival runs. Each column pools two fresh processes with resident SAM video/state and two with both offloaded.

| Worker and reload policy | Default allocator | Expandable segments |
|---|---:|---:|
| Native, keep Alice live | 0/4 | 4/4 |
| Native, park Alice and preserve features | 0/4 | 4/4 |
| Native, park Alice and discard cached features | 0/4 | 4/4 |
| Djinn, GPU checkpoint, keep Alice live | 0/4 | 0/4 |
| Djinn, GPU checkpoint, park Alice | 0/4 | 0/4 |
| Native, wait for Alice to close | 4/4 | 4/4 |
| Djinn, wait for Alice to close | 4/4 | 4/4 |

Native with expandable segments needed no explicit park. With Alice live, both tracks finished a median 1.145 s after Alice went idle in the resident placement and 1.146 s in the offloaded placement. Every late-arrival run completed both tracks (28/28 per allocator). The earlier claim that only draining completed the early schedule holds for the default allocator in this matrix.

The allocator comparison repeated the original two-user 1,000 MiB schedule in 112 fresh processes. Each arm, policy, placement and arrival had two processes per allocator. Each matched pair ran in adjacent slots and the allocator order reversed in the second block. Every worker recorded the number of expandable segments it actually used. Source hashes, memory high-water marks, allocator failures and returned mask hashes accompany its offers. Bob's early request arrived one second before Alice's correction was due. The late request arrived half a second after her correction was due. These are controlled release times for two fixed clips. [Default allocator](review/default_summary.json) · [Expandable segments](review/expandable_summary.json) · [Original experiment](REPORT.md)

## Where to keep the committed checkpoint

Djinn normally stores the opaque, serialized checkpoint on the worker device. Restoring it for a transition already materializes its bytes on the CPU. The new opt-in `--host-continuations` keeps the committed manifest and payload in host RAM and restores SAM tensors to their recorded devices. The predictor, generation pin, authority check, CAS, immutable reply and replay follow their existing paths. The adapter fences the SAM execution stream before publication even when the store device is CPU. The video and state offload options remain independent.

With expandable segments, both clients finished in all four host-backed runs, with zero allocator OOMs. None of the four GPU-backed runs finished both tracks. With the default allocator, both checkpoint locations recorded 0/4 joint completions.

| SAM video and state placement | Bob preview, GPU → host checkpoint | Alice correction, GPU → host checkpoint | Both tracks, host checkpoint | Peak sampled host checkpoint bytes |
|---|---:|---:|---:|---:|
| Resident | 932 → 942 ms | 321 → 489 ms | 1.777 s | 82.8 MiB |
| Offloaded | 952 → 1,071 ms | 372 → 496 ms | 2.013 s | 106.8–109.0 MiB |

Each latency is a two-process median under expandable segments. Preview and correction latency start at the corresponding user’s release. Joint completion starts when Alice goes idle. Both clients’ tracks matched their isolated mask references. Alice paid more latency for her correction with a host-backed checkpoint in both placements.

The correction trace for the injected lost-reply case shows where transfer volume changed. With resident SAM state, recorded host/device copies for the committed correction fell from 161.5 to 81.0 MiB. With offloaded state they fell from 185.3 to 80.7 MiB. Host placement removes one device-to-host read and one host-to-device write of the serialized checkpoint. The adapter still reconstructs execution tensors and serializes the next committed state. [GPU-backed traces](review/qualification) · [Host-backed traces](host_qualification)

The dedicated comparison used 16 fresh Djinn workers and the early **hold** schedule. Both checkpoint locations had the same offer order rules and memory observer. Physical store inventory established where the committed bytes lived. The reported host figure covers sampled committed checkpoint storage. Process RSS, transient candidate snapshots and a host-memory admission limit were outside the measurement. [Checkpoint measurements](checkpoint_summary.json) · [Per-offer storage and allocation evidence](checkpoints)

## Implementation and grading findings

* Native parking previously copied distinct PyTorch storage handles independently, even when an offset DLPack view shared the original allocation. Writes to the restored base then failed to reach the view. Parking now rejects such overlapping handles before publishing state. It preserves ordinary strided aliases and the conjugate and negative view bits when moving dense tensors. The CUDA regression checks that a refused park leaves the live revision usable.
* A parked native session could restore GPU state before rejecting a malformed edit, a track with no object, or an exhausted reply budget. Those checks now run on parked metadata. Exact replay and close also work while the state is parked.
* The old timing receipts stored a verified-mask count. The new receipts retain the digest of each returned mask, the bound generation, per-worker source hashes and allocator evidence. The grader replays request eligibility, predecessor and revision order, retry eligibility, close/cleanup ownership and wait times. Delivery time ends at the verified response. A separate timestamp records the observer's CUDA fence.
* Regrading the archived 56 workers reproduced the published summary byte-for-byte. Those receipts support their original default-allocator comparison. Independent digest verification applies to the new receipts. The original two-process cells and the new cells support a capacity finding on this workload. The production tail latency remains unknown.

All 62 worker, receipt, scheduling, position, wire-mask and admission regression tests passed. All 89 registered-transition, fencing and continuation-bundle tests passed. Separate real-A40 hot-reload checks at 1,536 MiB matched all 14 host-checkpoint and all 28 native park outputs against their isolated masks and full-resolution logits. The fault suite passed 2,388 native and 2,394 Djinn checks per placement in each qualification. A final smoke run from the integrated worktree completed both tracks with expandable segments and a host checkpoint. Both qualification source maps matched that worktree. [Host checkpoint reload](host_reload_audit) · [Native park reload](review/park_audit) · [Fault qualification](host_qualification)

The allocator campaign used the worker and runner sources in commit `6e94e88`. The checkpoint campaign includes the subsequent opt-in host path. Each manifest identifies the exact runner and worker sources by SHA-256. Both arms and their oracles used the same SAM installation with its optional postprocessing extension unavailable.

Run all comparisons and audits from the study worktree with `bash experiments/sam2_edit_recovery/position_study/arrival_study/reproduce.sh`. The script prints the new results directory.
