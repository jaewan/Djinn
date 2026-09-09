# Equal-information Ray P2 results v2

Protocol: `asplos_equal_information_ray_p2_protocol_v2.md`. Direct-storage
baseline/harness commit: `27bfc4a`. Artifact:
`artifacts/asplos/equal_information_ray_p2_v2_20260820_27bfc4a`.

## Verdict

`PRACTICALLY_INCONCLUSIVE`.

At 512x512, the median Ray/Djinn boundary ratio was **1.306**: Djinn was about
23% faster by the inverse ratio. All five runs favored Djinn. At 1024x1024 the
median ratio was **0.740**: Ray was about 35% faster, and all five runs favored
Ray. Both arms were correct in all runs; every measured request had no tensor
payload; all clients saw zero CUDA devices; actor, StorageGraph worker, client,
and provisioner were distinct processes.

Ray independently cloned exactly one declared writable backing storage and
fenced writes to non-writable authoritative aliases. Djinn cloned and hashed the
same storage, but derived the write closure automatically from the captured ATen
graph. V2 reduced Ray's 512x512 ratio from v1's 1.67 to 1.31 and reversed the
larger-size result, attributing much of v1's gap to safe-codec serialization.

## Interpretation

Resident handles, version fencing, alias-aware staging and retry receipts are
reproducible with Ray/PyTorch. Djinn has no general performance-exclusivity claim
on frozen P2. Its remaining differentiator is integration: the application
supplies ordinary PyTorch and Djinn derives the storage/effect closure; the Ray
baseline requires an explicit writable-handle declaration and bespoke actor
machinery. A real application must show that this automation changes engineering
cost, correctness, or end-to-end performance. No physical-network claim follows.
