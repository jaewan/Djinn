# Deep-research brief: Does any real workload need Djinn 0x20 semantic continuation?

**Purpose:** Paste this **entire** document into a web-enabled Deep Research session. The researcher **has no access** to the Djinn machines, git worktrees, or source. **This document is the complete description of the system under test.** Do not fetch a private repo. Do not invent extra features. Do not fall back to an older “Tensor Process / RemoteTensor / 0x1E” story if a detail is missing: treat missing detail as **out of scope**, not as a license to substitute a different Djinn.

**Date:** 2026-08-23  
**Supersedes:** `DJINN_APPLICATION_DEEP_RESEARCH_PROMPT_20260822.md`

**Why this supersedes the 22 Aug brief.** That brief asked whether a **Tensor Process** (location-independent PyTorch context with an exact eager `RemoteTensor` plane, a compiled-region plane, Text/Data/Stack as OS segments, and an eight-criterion conjunction including “no Python and no containers”) has a real application. A Deep Research run produced a reasonable **STOP** on that conjunction, but it evaluated the **wrong kernel**, padded its census with previously frozen negatives, and treated “no Python AND no containers” as a required AND that makes the empty set almost tautological in 2026.

This brief asks the question the **implemented** system can actually test:

> Does a naturally occurring workflow obtain a **material benefit** from Djinn’s **0x20 continuation contract** over an **equal-information actor**, an explicit unique-storage state machine, or opaque process/GPU snapshot restore?

A correct final answer may be **no**. The project scientific verdict remains **`NO_DEFENSIBLE_ASPLOS_CORE`** until new **primary** evidence appears. Engineering of 0x20 is far enough along to test the thesis. More wiring is not the bottleneck.

---

## 0. Non-negotiable rules

1. **Evaluate 0x20 ProcessAuthority only.** Opcode `PROCESS_AUTHORITY = 0x20`. Snapshot date 2026-08-23, git `ce925cf`, branch `research/production-continuation-hardening-v1`, engineering verdict `HOLD_HARDENED_PRODUCTION_CONTINUATION_SLICE`.  
   Do **not** score `TENSOR_PROCESS_ADOPT/EXECUTE` (0x1E/0x1F), `RemoteTensor`, `djinn.compile`, LazyTensor, Text/Data/Stack as OS segments, or Sprite-style process migration as the system under test. Section 2.12 describes 0x1E/0x1F only so you do not confuse the two spines.

2. **Do not reuse frozen G0/G4 counts as this study’s N.** 39 secure-audit + 12 protected-data + 16 torchvision effect-census transactions are **prior adverse evidence**. Cite as background. Do not write “N = 67.” Your N is only episodes **you** reconstruct from sources you opened.

3. **Prefer five deep reconstructions over thirty shallow rows.** If the landscape is empty, say so after a documented search. Do not invent rows.

4. **Silence is `UNKNOWN`, never yes.**

5. **Do not require the old eight-way AND.** Do **not** require that a workload forbid both arbitrary Python **and** approved containers unless **that operator’s own policy** says so. 0x20 **runs registered Python transition implementations** already present on the worker. The distinctive claim is **storage-faithful continuation**, not a tensor-only sandbox.

6. **Equal-information actor first.** The actor may hold live `torch.Tensor`s that share storage, two methods `p1`/`p2`, versions, and a `request_id` receipt map. If that actor is equally simple and effective, the candidate **dies**. Compare against pickle-by-name only if the real system pickle-by-names today **and cannot switch**.

7. **Do not design a fixture.** The compound alias fixture (Section 2.8) already exists and **cannot** prove application need.

8. **Do not recommend more Djinn wiring** (TLS, WAL, KV adapter, activation adapter, compiler, ring, scheduler, 0x1F lifecycle, two-host demo, eager plane) unless a reconstructed episode **requires** a named mechanism that 0x20 lacks.

9. **Primary sources** for load-bearing facts. Pin URL, date, version/commit.

10. **No hidden chain-of-thought.** Report assumptions, evidence, counterfactuals, uncertainty, disconfirming evidence, decision rules.

Do not ask the sponsor which application they hope will win.

---

## 1. Role

Skeptical systems + ML-systems + PyTorch-storage review team. ASPLOS/OSDI/SOSP referee standard. Decide whether **0x20 semantic continuation** has a real user that incumbents do not already serve.

---

## 2. Djinn 0x20 — complete design (no repo required)

Treat this section as ground truth for the implementation. It is **not** an ASPLOS result. Environment it was demonstrated on: Python 3.11, PyTorch 2.8+cu128, CUDA 12.8, NVIDIA A40. Focused continuation suite: 246 passed. Full-repo pytest: 1863 passed / 51 failed (failures classified pre-existing; not used as a green-repo claim).

### 2.1 One-sentence kernel

**A worker-hosted process is a frozen unique-storage graph plus views.** Clients do not upload Python. They **advance** the process by naming a **content-addressed transition** already admitted on the worker. Isolation is **clone every unique storage the transition may observe**, run on the clones, **publish only the write-set** via compare-and-swap, then install an in-memory receipt. Later, a **different** admitted transition can run on the **same** storages. Park/restore change residency, not versions. Detach/adopt rotate a bearer capability. Worker process death is **typed loss**.

### 2.2 What problem it claims to attack (hypothesis, not a finding)

Opaque snapshot (CRIU, NVIDIA `cuda-checkpoint`, Dynamo Snapshot) restores a **process image** (CPU VM, CUDA context, graphs, fds). A Ray/Monarch **actor** keeps live PyTorch objects and calls another Python method. 0x20 claims a third contract:

> Named unique storages and views survive across **independently selected admitted programs**, with clone isolation, write-set publication, request-id receipts, and explicit park/handoff, **without flattening aliases**.

PyTorch already has local views (`tensor.view`, slices, `.T`, `.diagonal`) that share `Storage`, and autograd version counters on in-place writes. 0x20’s bet is that this **topology must survive a remote continuation boundary** (new program, new client capability, idle park, reply retry) in a way that flattening, per-tensor pickle, or opaque snapshot does not serve as well.

**That bet is unproven.** This research exists to find or rule out a real episode.

### 2.3 Two spines — do not mix them

| | **0x1E / 0x1F Tensor Process** (older training slice) | **0x20 ProcessAuthority** (candidate) |
|---|---|---|
| Opcode | `TENSOR_PROCESS_ADOPT=0x1E`, `TENSOR_PROCESS_EXECUTE=0x1F` | `PROCESS_AUTHORITY=0x20` |
| Program | One **certificate** (exported graph + effect lineage) pinned at adopt | **Many** content-addressed transitions from an admitted catalog |
| Changing programs | **No.** Execute must reuse the same certificate | **Yes.** Advance names `transition_digest` |
| State | Shared immutable **Text** + private two-version **Data** | Unique **storages** + **views** (no Text/Data OS split on this path) |
| Isolation | Copy active Data → inactive slot; flip after validate | Clone **all observed unique storages**; publish write-set only |
| Park of live Data | **Not** wired to 0x1E Data | `park` / `restore` ops on 0x20 process state |
| Reconnect | Adopt is create-once (`DUPLICATE_ADOPT`) | `detach` + `adopt` with token rotation |
| Public client object | Coordinator RPCs only | Coordinator `process_authority_rpc` only; no sugar SDK |
| Status | Vertical training slice; lifecycle unfinished | Hardened continuation slice; freeze as evaluation candidate |

Wire protocol **version stays 6**. 0x20 is an **additive** opcode. Discovery is `GET_CAPABILITIES` fields, not “the enum contains 0x20.” Frozen tests still list opcodes only through 0x1F; that is known contract-test debt, not absence of 0x20.

**This study evaluates the right-hand column only.**

### 2.4 Transport and discovery

- Persistent TCP. Frame: **1-byte `MessageType` + 8-byte big-endian length + body**. Body is the project’s typed serializer (not pickle of client Python).
- 0x20 has its **own** persistent channel, not multiplexed onto 0x1D state-program or 0x1E/0x1F.
- `GET_CAPABILITIES` advertises (among other things):
  - `protocol_min_version` / `protocol_max_version` / negotiated `protocol_version` (6)
  - `worker_generation` (int, from env)
  - `worker_process_epoch` (string; changes when the worker **process** is new)
  - `process_authority_wire_schema` = `"djinn.process.authority.wire/v1"`
  - `process_authority_opcode` = `0x20`
  - `process_authority_catalogs` = `[{name, digest}, ...]`  
    Catalogs are **content-bound**. Name-only env `DJINN_PROCESS_TRANSITION_CATALOG=compound` is **refused**; it must be `name@digest`.
- Client coordinator method: `process_authority_rpc(request_dict)` sends schema+op on 0x20 and returns a dict or a typed error.

### 2.5 Wire schema

`schema` must be `"djinn.process.authority.wire/v1"`.

**Ops:** `create`, `advance`, `park`, `restore`, `detach`, `adopt`, `destroy`, `snapshot`, `admit`.

**Capability** (on ops that mutate a live process):

```text
capability = {
  "process_id": "process-" + 32 hex chars,   # regex ^process-[0-9a-f]{32}$
  "owner_id": nonempty str,
  "generation": int,                         # increments on successful adopt
  "token": 43-char URL-safe 256-bit token,   # regex ^[A-Za-z0-9_-]{43}$
  "worker_process_epoch": optional str       # if present and ≠ worker's epoch → PROCESS_WORKER_GENERATION_LOST
}
```

Tokens are **bearers**. The server stores **SHA-256 digests**, not plaintext, for capability and adoption tokens. The client must retain the plaintext token. Retry of `detach`/`adopt` is digest-safe without the server remembering plaintext.

**Field allowlists** (unknown field ⇒ `PROCESS_UNKNOWN_FIELD`):

- `create`: schema, op, request_id, owner_id, continuation_header, continuation_payload, process_id, capability_token
- `advance`: schema, op, request_id, capability, transition_digest, expected_versions, inputs
- `park` / `restore` / `destroy` / `snapshot`: schema, op, request_id, capability
- `detach`: those plus `adoption_token`, optional `park` bool
- `adopt`: schema, op, request_id, owner_id, adoption_token, next_capability_token
- `admit`: schema, op, request_id, catalog, expected_digest

**Bounds:** request_id ≤ 128 chars; strings ≤ 256; continuation payload ≤ 64 MiB; JSON depth ≤ 64; inputs ≤ 64 fields; per-input tensor ≤ 16 MiB; aggregate inputs ≤ 32 MiB.

**Canonical request digest** (replay key for advance): SHA-256 of canonical JSON of the request **excluding** serializer traffic keys and **excluding plaintext tokens**. Capability contributes `{process_id, owner_id, generation}` only. Native replay for advance additionally folds session/continuation ids, transition digest, schema version, state-id map, expected versions, and **full input tensor bytes**. A second `advance` with the same `request_id` and the same digest returns the stored receipt with `replayed=True`. Same `request_id`, different digest ⇒ collision error. The wire helper that used `json.dumps(..., default=str)` is **not** the native replay key; do not cite it as the publication identity.

**Error codes (closed set):**  
`PROCESS_UNKNOWN_IDENTITY`, `PROCESS_STALE_CAPABILITY`, `PROCESS_DETACHED`, `PROCESS_NOT_FOUND`, `PROCESS_DESTROYED`, `PROCESS_TOMBSTONE_EXPIRED`, `PROCESS_MALFORMED`, `PROCESS_OVERSIZED`, `PROCESS_UNKNOWN_FIELD`, `PROCESS_VERSION_CONFLICT`, `PROCESS_TRANSITION_COLLISION`, `PROCESS_TRANSITION_REFUSED`, `PROCESS_STORAGE_TOPOLOGY_UNSTABLE`, `PROCESS_PLACEMENT_REJECTED`, `PROCESS_OWNED_STATE`, `PROCESS_UNSUPPORTED`, `PROCESS_WORKER_GENERATION_LOST`, `PROCESS_CATALOG_MISMATCH`.

### 2.6 State model: unique storages, views, versions

A process is **not** a bag of independently owned tensors.

**Unique storage.** One contiguous allocation (nbytes, device class, dtype of the backing). Identity is a `storage_id` assigned by the continuation bundle, **not** a CUDA virtual address and not a Python `id()`. Zero-byte storages get **distinct** ids (all empty tensors report `data_ptr()==0`; grouping by pointer would invent false aliases).

**View.** A named tensor is a descriptor:

```text
(name, storage_id, dtype, shape, stride, storage_offset, requires_grad=false)
```

Rebuild uses `tensor.set_(untyped_storage, offset, shape, stride)` (as_strided family). Two names that share `storage_id` **are** aliases. In-place mutation through one name is visible through the other.

**Logical version.** Each unique storage has an integer version. `advance` sends `expected_versions` for **every** unique storage. Mismatch ⇒ `PROCESS_VERSION_CONFLICT` (or authority error wrapped as such). Successful publish of a storage increments **only that** storage’s version. Park/restore **must not** change versions.

**Topology freeze.** After execute, unique-storage id set, nbytes, device class, and the full view table must be **identical** to before. New storages, resized storages, or rewritten view metadata ⇒ `PROCESS_STORAGE_TOPOLOGY_UNSTABLE`. 0x20 is **not** a heap that grows new parameters mid-process.

**Continuation bundle `djinn.continuation/v4`** (create payload):

- Header: JSON, closed metadata types, **no pickle**.
- Payload: concatenation of **storage** byte ranges (not per-tensor). Each storage has a checksum; the bundle digest hashes the **header**; the header contains per-storage digests, so payload is bound transitively.
- Decode/restore **always** validate. Storage bytes are copied out of caller memory at build time (later mutation of the caller’s tensor cannot reach the bundle).
- `requires_grad` views are refused on the storage-native path.
- `generators_consumed` (RNG) is declared and **refused**; this contract does not carry RNG.
- A bundle **may not span device classes** unless opted in (AdamW `step` on CPU vs `exp_avg` on GPU is a known refusal; carry 0-dim scalars as metadata floats).

Create seeds the store from the bundle, records topology + versions (typically 0), binds a session/epoch, and returns a capability for `generation=0`.

### 2.7 Advance (the transactional core)

`advance` is the only op that may mutate storages.

**Inputs:** capability, `transition_digest` (hex content hash of the registered spec, **not** a nickname), `expected_versions`, `inputs` (small tensor/scalar map).

**Server algorithm (storage-native path):**

1. Authenticate capability: process exists, attached, owner matches, generation matches, token digest matches. If `worker_process_epoch` is supplied and differs ⇒ `PROCESS_WORKER_GENERATION_LOST`.
2. Look up receipt keyed by `("advance", request_id)`. Hit + same digest ⇒ return prior receipt, `replayed=True`. Hit + different digest ⇒ collision. Miss ⇒ continue.
3. Resolve `transition_digest` in the worker **TransitionRegistry**. Unknown ⇒ refused. The registry holds **pre-admitted Python callables** plus schemas. Clients cannot upload those callables on the data plane.
4. Check `expected_versions` names every unique storage and matches current versions.
5. Compute **writable** unique-storage ids from the spec’s `write_views` (view names → storage_ids). If `write_views` is empty, the write set is **all** process storages (conservative). Missing view name ⇒ error.
6. Under copy-accounting: for each unique storage the callable may **observe**, `stage` **privately clones** it (`stage_unique_storage`). The callable never receives the live store allocation. Staging bytes count **every clone**. `certified_writable_bytes` counts the **write-set** only.
7. Rebuild views on the clones with `set_`. Run the registered callable. It may in-place-mutate write views. Writes to a declared read-only unique storage mutate **only the clone**; they are **not** published (plant: read-only store version stays 0).
8. Topology check on the staged graph (Section 2.6 freeze).
9. `publication_updates`: only unique storages that are in the write-set **and** whose bytes changed. Unchanged write-set storage can skip publish.
10. `PersistentStateStore.publish_transferred_storages` — compare-and-swap / ownership-transfer of those storages, under a session **publication_guard** (epoch). Then `on_commit` installs the in-memory receipt (versions, outputs, copy_accounting, `worker_process_epoch`, `replayed=False`).
11. **Linearization honesty:** pointer swap then receipt dict-write. If `on_commit` **raises**, there is **no CUDA rollback**. Do not call this atomic beyond that cut. External effects (files, NCCL, other processes) are **not** covered.
12. Reply the receipt. Test hook `_drop_process_authority_reply` closes the socket **after publication, before any reply byte**. A new TCP client retrying the same request_id gets `replayed=True` and **does not run the callable twice** (planted on compound P1).

**Crash cuts** used in tests (in-process): `before_execution`, `after_execution_before_publication` (effect-free), `after_publication_before_reply` (receipt already installed).

**Physical model during an advance:** live unique storages plus private clones of observed unique storages. After success, clones of unpublished storages are dropped; published write-set storages replace live ones. Approximate peak is **live + clones**, not a second full training replica unless the write-set is everything.

**What advance is not:** not per-operator RPC; not autograd-across-the-wire; not distributed checkpoint; not “exactly-once” for anything except this publication+receipt pair on this worker generation.

### 2.8 Catalog admission and the compound control (not an application)

**Admit** is administrative, not a user program upload.

```text
admit { catalog: "compound", expected_digest: "<sha256 of frozen catalog artifact>" }
```

Mismatch ⇒ `PROCESS_CATALOG_MISMATCH`. Success registers named transitions into the worker registry and records the catalog digest. `GET_CAPABILITIES` then advertises `{name, digest}`.

**Only catalog implemented for the claim-bearing path:** `"compound"`.

**Compound fixture (correctness control, 640 bytes default):** one `int64` storage `8×10` (80 elements × 8 bytes = 640). Five **views** of that **one** storage:

| View name | Definition | Notes |
|---|---|---|
| `whole` | `arange(80).reshape(8,10)` | Contiguous base |
| `transpose` | `whole.T` | Same storage, swapped stride |
| `window` | `whole[1:-1, 1:-1]` | Offset interior 6×8 |
| `even_columns` | `whole[:, ::2]` | Strided columns |
| `diagonal` | `whole.diagonal()` | Offset diagonal |

**P1** `compound/p1-window-add/v1`: `window.add_(delta)`; probe `int(transpose[1,1])`. Write views: `window`.  
**P2** `compound/p2-stride-scale-diagonal-add/v1`: `even_columns.mul_(scale)` then `diagonal.add_(bias)`; probe `int(whole.sum())`. Write views: `even_columns`, `diagonal`.

Flattening the five names into five independent tensors **changes results**; `torch.equal` against a native aliased run detects it. That is why the fixture exists.

**Planted copy accounting example:** two unique storages of 64 bytes, one read-only, one written: staging **128**, certified writable **64**.

**This fixture is forbidden as application evidence.** Passing Djinn vs actor on compound proves **alias flattening is detectable** and **both arms can refuse to flatten**. If they match, that is compatibility. If they diverge, that is a bug. Neither is “someone needs a continuation kernel.”

### 2.9 Park, restore, snapshot, destroy

- **`park`:** move every continuation unique storage to the parked residency **without** changing logical versions. Process remains the same id/generation/capability. Intended for idle HBM reclaim while keeping semantic identity.
- **`restore`:** opposite placement, versions still unchanged.
- Park of **0x1E Tensor Process Data** (live StorageGraph tensors + inactive slot) is a **different** subsystem and is **not** this op. Do not import that gap into the 0x20 evaluation except as “the other spine still cannot park.”
- **`snapshot`:** capability-gated read of process identity / versions / topology-scale metadata (not an unauthenticated inventory of all processes). Wire snapshot requires a capability.
- **`destroy`:** idempotent teardown, tombstone, release store entries, close the capability’s epoch. Replay of destroy on a matching tombstone returns `replayed=True`.

Park/restore do **not** recapture CUDA graphs for 0x1E. 0x20 storage-native path does not claim portable CUDA-graph process state. If a transition used address-keyed CUDA graphs, a true **migrate to another process** would recapture; 0x20 does **not** implement cross-machine migrate.

### 2.10 Detach / adopt (planned handoff, not transparent reconnect)

**Detach** (caller already holds a capability):

- Caller **generates** `adoption_token` **before** the RPC and keeps the plaintext.
- Server stores `SHA256(adoption_token)` only, plus a digest of `(process_id, generation, request_id, adoption_digest, park_flag)`.
- Sets `attached=False`. Optional `park=True` parks first.
- Retry with the **same** request_id and token returns the same `AdoptionReceipt` (ack-loss safe).
- A different detach while already detached ⇒ `PROCESS_DETACHED`.

**Adopt:**

- Caller presents `adoption_token` and a **new** `next_capability_token` (also client-generated).
- On success: `generation += 1`, session epoch bumped, old capability digest replaced, adoption digest consumed, `attached=True`.
- Retry of the same adopt request_id after success replays the new capability (ack-loss safe).
- Wrong token / already attached / owner mismatch ⇒ `PROCESS_STALE_CAPABILITY`.

**Stale capability:** after rotation, advance/park/… with generation 0 or the old token ⇒ `PROCESS_STALE_CAPABILITY`.

**What this is not:**

- Killing the client **before** it holds an adoption token does **not** mint transferable authority. There is **no** owner secret, signed macaroon, tenant principal, or automatic “any client with the process_id may reconnect.”
- Epochs fence **stale publication**, they are **not** authentication.
- Threat model: **cooperative / trusted cluster**. Do not write “secure multi-tenant ownership” or “transparent reconnection after laptop crash.”

**Receipt replay vs handoff:** lost **reply** after successful advance is solved by retrying the same `request_id`. Lost **client** without a token is **not** solved.

### 2.11 Worker generation and failure

- `worker_process_epoch` is a string on the worker process (resource reporter). Copied onto receipts.
- A **new** `ProcessAuthority` instance (new worker process) has a new epoch and an **empty** process table. Old process ids are not hosted. Using an old capability with the old epoch ⇒ `PROCESS_WORKER_GENERATION_LOST` (coordinator may surface `RemoteExecutionError`).
- `WorkerSupervisor` **can** SIGKILL a child in general worker code, fence the public listener, and set generation-failed. **No test SIGKILLs a live CUDA child that is hosting 0x20.** Do not claim that OS cut. Typed epoch + empty successor is **honest loss**, not CUDA heap discard.
- Receipts are **in-memory**. Worker restart loses registrations, catalogs, Text/Data of 0x1E, 0x20 processes, and receipts. Client must **create** again. This is **not** continuation across worker PID death. No WAL.

### 2.12 Locks, adapter seam, independence

- Table lock then per-process lock. Never reverse. `create` reserves under table lock, seeds **without** holding the table lock, publishes the live row under table lock again. Unwind drops process lock before re-taking table lock.
- `ContinuationProcessAdapter` is the **first** `ProcessStateAdapter`: `stage` / `execute` / `publication_updates`. `ProcessAuthority` still owns locks, receipts, publication, catalog. A second adapter (KV, activations, compiler capsule) is **not** implemented (`DEFER_ADAPTER_*`). Do not recommend one without G1–G6.
- **`NetworkProcessActor`:** separate process/tables/versions/receipts/topology; speaks the same 0x20 schema for the compound ops; **must not** import `ProcessAuthority`, adapters, or `PersistentStateStore` (AST plant). It clones storages and can match compound P1/P2/lifecycle. Copy accounting may differ (actor may count all clones as certified). It is the **equal-information control**, not an application.

### 2.13 Worked plant (what “wired” means)

End-to-end test on real TCP 0x20:

1. `GET_CAPABILITIES` → opcode 0x20, catalog `{name, digest}`  
2. `admit` compound @ digest  
3. `create` from aliased continuation bundle  
4. `advance` P1 (`window` write)  
5. `detach` with `park=True` and client-held adoption token  
6. `adopt` with new capability token (generation 1)  
7. `restore`  
8. `advance` P2 (`even_columns` + `diagonal` writes) with **P1’s post-versions**  
9. Advance with **generation-0** capability → stale rejection  
10. `destroy`

Plus: TCP drop after publish before reply → retry `replayed=True`. Plus: new ProcessAuthority with different epoch does not host old ids.

That is **mechanism completeness on a 640-byte fixture**, not application value.

### 2.14 Honest non-claims (forbidden in your report unless you find new primary evidence)

- ASPLOS-ready, ultimate Djinn, transparent PyTorch, universal interception, 2000 operators, 70B-on-24GB, density/SLO paper numbers from withdrawn OSDI claims.
- Exactly-once in general; durable execution; TLS; signed catalogs; SHA-256 as publisher identity.
- Transparent reconnect; multi-tenant auth; migration across machines; CUDA-graph portability.
- Application value of the compound fixture; latency wins on 640 bytes.
- Worker-restart continuation; live Supervisor CUDA SIGKILL.
- Unification of KV cache, activations, and 0x20 Data under one residency.

### 2.15 Comparison cheat-sheet for substitutions

| Need | 0x20 | Equal-info actor (live tensors) | Explicit `storages[id]+views` | CRIU / cuda-checkpoint / Dynamo Snapshot |
|---|---|---|---|---|
| Keep aliases across two programs | Yes, if both admitted | Yes, if both are methods on one actor | Yes, if you implement views | Yes, but P2 must already be in the image; changing program ⇒ new image or load code in restored Python |
| Clone isolation / write-set publish | Yes | Only if you write it | Only if you write it | No (full image) |
| Reply-loss exactly-once publish | Receipts in RAM | If you add request_id map | If you add it | Not that contract |
| Planned handoff | detach/adopt | New handle / named actor | DIY | Snapshot file + restore |
| Abrupt client death, no token | **No** | Named detached actor **can** | DIY | Snapshot if you already took one |
| Worker PID death | **Loss** | Loss unless actor store/WAL | Loss unless you persist | **The point** of snapshot |
| Idle HBM | park op | `.cpu()` / explicit | explicit | unmap/sleep as in vLLM+Dynamo |
| Forbid client Python | Transitions pre-registered | Usually allows methods | N/A | Restores whatever Python was there |
| KV / LoRA serving | **No** | No | No | No |

**Sprite (Berkeley network OS, 1987–1991) is a design ancestor, not a claim.** Lessons: reusable abstraction, execute near state, relocate at semantic boundaries, transfer authority not just bytes, no residual deps. **Limit:** Sprite migration kept a **home node** and forwarded location-dependent syscalls. 0x20’s desired no-home-machine property is a **goal**, not Sprite-as-built. 0x20 still dies with the worker process. Do not write that Sprite had no home residual, and do not write that 0x20 achieves Sprite migration.

---

## 3. Prior adverse evidence (binding; not your N)

Do not re-litigate unless a **new primary source** overturns a frozen fact:

- Competent Ray/actor substitution: actors matched or used less application code.
- AdaBN / all-buffers isolation matched native (`ALL_BUFFERS_TIE`).
- Secure-model audit: 0/39. Protected-data: 0/12. External crawl H6 vLLM #40038 unrelated; crawl cancelled.
- Six natural workloads: none admitted under then-current continuation contract.
- Compound P1/P2: both Djinn and the actor match.

A 22 Aug Deep Research report argued **STOP** on the **old eight-criterion Tensor Process** using NDIF, Monarch, TorchStore, vLLM LoRA RFCs, PySyft, AWS Clean Rooms, Modal, NVIDIA confidential containers. **Believe that STOP for that conjunction.** This study is **not** a retry of that conjunction. You **may cite** those incumbents; you **may not** copy that scorecard as if you reconstructed those transactions.

Take as strong incumbents (pin current docs):

- **Monarch** — PyTorch actors, process meshes, persistent cluster, notebook attach, debugging.
- **Ray** — stateful actors; default actor tasks at-most-once; unavailability does not tell you if the call ran.
- **NDIF / nnsight** — sandboxed remote intervention programs; unsaved tensors die at request end; `session(remote=True)` batches traces in **one** request.
- **vLLM + TorchStore** — LoRA/sleep/version/weight-sync as serving/RL APIs, not general program shipping.
- **PySyft / Clean Rooms / confidential containers / Modal sandboxes** — governed Python or containers. Relevant only if **your episode’s operator** actually forbids them.

---

## 4. Exact research question

Find **zero or more independently produced episodes**:

```text
persistent unique-storage state S
    + admitted program P1  ->  result R1
    -> observer chooses P2 only after R1
    + same storages/views S (not a fresh flatten)
    -> result R2
```

Survive only if **all** are `VERIFIED_YES` from primary evidence:

| ID | Gate | Fail if |
|---|---|---|
| **G1** | **External origin.** Published system, operator-attested production sequence, maintainer issue with a real episode, or deployed product. | You or Djinn invented it; it exists to exercise aliases. |
| **G2** | **Adaptive program choice.** `P2` cannot be fixed before `R1`. Not merely new prompts, batch data, hyperparameters, adapter IDs, scales, or routing weights. The **operator graph, mutation set, or write-view set** changes. | Fixed train/serve loop; LoRA ID swap; same solver with new parameters. |
| **G3** | **Same aliased/versioned storages.** Views, in-place mutation, or unique-storage identity are load-bearing. Named-tensor clone, `state_dict` flatten, or pickle-per-tensor would be **wrong** or **materially more expensive** in the real system. | Values/IDs suffice; tying is `nn.Parameter` sharing in one module; `torch.save` of one graph already preserves sharing. |
| **G4** | **Continuation boundary.** Retry after reply loss, planned detach/adopt, park/restore across idle, or fresh client attach to **the same** storage graph is actually required. | Ordinary job; request-local state; NDIF-style discard. |
| **G5** | **Equal-information actor loses.** After a live-tensor actor with two methods and optional `request_id` map is allowed, Djinn still wins on **correctness, recovery, bytes moved, memory capacity, or a large engineering reduction** — measured or tightly inferred. | Actor is enough; explicit `dict[storage_id, tensor]` is enough; CRIU/`cuda-checkpoint` is the right restore if the need is “bring the process back.” |
| **G6** | **Fits 0x20 without becoming another system.** No client Python upload, no KV pager, no FSDP fixer, no debugger, no privacy platform. At most **one** missing 0x20 mechanism, named. | Serving it requires Monarch+debugger, vLLM, or PySyft-shaped governance. |

**Materiality (preliminary, not a correctness eraser):** persistent mutable unique storage ≳ 16 MiB, or ≳ 50 ms to recompute/reload, or a documented correctness bug when aliases flatten; admitted region coarse enough for a physical-network RPC (≳ 50 ms device work unless you measure otherwise).

**STOP** if none survive G1–G6.  
**NARROW** if exactly one independent episode survives.  
**STRONG** only if two episodes from **different independently motivated classes** survive, and neither is a Djinn fixture.

---

## 5. Method

### Phase A — Landscape without Djinn words

Start from application classes, not from “alias” or “Tensor Process.” Cover at least these classes **enough to know you looked** (no fake row required):

- interactive scientific / inverse-design / experiment steering;
- online / continual / test-time adaptation;
- RL **policy-code** or algorithm change (not weight sync);
- model editing / interpretability **beyond** NDIF’s documented request-scoped activations;
- robotics / closed-loop perception with persistent maps or filters;
- multi-tenant inference **only if** persistent mutable state is not “just KV/LoRA APIs”;
- training-time tied weights / FSDP2 shared params / quantized packed subclasses — only if the **application** crosses a continuation boundary;
- any **operator-attested** “we pickle tensors by name and views break” service.

Do **not** re-admit AdaBN, canonical prompt-to-prompt, NDIF request-local interventions, vLLM LoRA lifecycle, or PySyft approved Python **unless a new primary source changes a frozen fact**.

Patents: mechanism reconnaissance only.

### Phase B — Reconstruct or discard

```text
Episode ID:
Source (URL, date, version/commit, quote):
Who chooses P1 and P2:
R1 that crosses the boundary:
Exact difference P1 vs P2 (ops, write views, graphs — not parameters):
S: tensor names, unique storages, views/aliases, sizes, owner, lifetime:
What happens if you flatten / clone-by-name / torch.save-one-graph / keep nn.Module:
Client-death / reply-loss / park / migrate: documented requirement or not:
Present-day engineering (code path):
Equal-info actor sketch (methods + live tensors):
Why that actor is not enough — or admit that it is:
CRIU / cuda-checkpoint / Dynamo snapshot: too much, too little, or the right tool:
0x20 fit: which ops from §2.5; what is missing:
G1..G6:
First decisive failure:
Disposition: SURVIVE / DIE / UNKNOWN
```

Incomplete load-bearing fields ⇒ `UNKNOWN` ⇒ cannot survive.

### Phase C — Mandatory substitutions (every would-be survivor)

1. Actor: live tensors, `p1`/`p2`, `request_id` map.  
2. Explicit unique-storage machine: `storages[id]`, view descriptors, versions, clone-on-write — no Djinn.  
3. Opaque snapshot if G4 is “process must come back.”  
4. Specialized incumbent if one exists.

If any substitute is enough, **DIE**.

### Phase D — Thought experiments (survivors only)

Bundle; ten-method API; actor; snapshot; flatten/semantic-erasure; client-death (**adoption token vs transparent** — 0x20 is the former); local framework fix; network coarseness; Sprite residual (home node, client fd); scale consequence.

---

## 6. Decision standard

Per episode: `SURVIVE` / `DIE` / `UNKNOWN` / `NOT_AN_EPISODE`

Overall:

- **`STRONG_OPPORTUNITY`** — two independent classes survive G1–G6.
- **`NARROW_OPPORTUNITY`** — one survives; focused prototype only, not a general Tensor Process paper.
- **`HYPOTHESIS_ONLY`** — constructed provider story, no primary episode.
- **`NO_APPLICATION_CORE`** — none survive; **stop** 0x20 application-led work; keep the kernel as an engineering artifact.
- **`INDETERMINATE`** — name the **single** missing artifact and who could produce it.

Do not resolve `UNKNOWN` by intuition.

---

## 7. Required output

### A. Executive verdict
One label, confidence, three decision facts. Develop / narrow / freeze artifact / stop.

### B. Kernel reconstruction
In your own words, **using only §2**: what 0x20 is and is not; how it differs from the 22 Aug Tensor Process brief; Sprite as lesson and home-node **limit**; why actor and snapshot are the real baselines. If you contradict §2, you fail.

### C. Landscape
Classes searched, sources, plausibility. **Do not pad.**

### D. Episode dossiers
Every serious candidate, including deaths. Full Phase B record.

### E. Substitution results

### F. Thought-experiment matrix
Survivors only; if none, omit.

### G. Architecture fit
Would serving the survivor keep 0x20 small or turn Djinn into Monarch/vLLM/PySyft?

### H. Claim ledger
Permitted / forbidden / unresolved. Pin citations.

### I. Next step or stop
If a survivor: **one** cheapest decisive experiment against the actor, A40-class GPU first, falsifiers, no new subsystem.  
If none: **STOP**. No catalog, eager-plane, two-host, scheduler, or paper polish.

---

## 8. Quality checklist (fail the report if any is yes)

1. Did you score 0x1E/0x1F or RemoteTensor as the candidate?  
2. Did you count 39+12+16 as this study’s N?  
3. Did you require “no Python and no containers” without an operator policy?  
4. Did you compare against pickle-by-name instead of a live-tensor actor?  
5. Did you treat LoRA IDs, prompts, or optimizer steps as program change?  
6. Did you treat local PyTorch/FSDP/checkpoint bugs as a continuation episode?  
7. Did you use NDIF session-internal traces as cross-request persistent aliases?  
8. Did you treat CRIU byte size as the comparison instead of semantics + recapture + allowed P2?  
9. Did you propose more Djinn islands without a surviving episode?  
10. Did you invent a fixture or reopen a frozen kill without new primary evidence?  
11. Did you claim transparent reconnect, WAL, TLS, signed catalogs, or live CUDA-child SIGKILL?  
12. Did you treat the compound 8×10 fixture as application evidence?  
13. Would an ASPLOS reviewer say the actor already does it?  
14. Did you assume access to Djinn source and then guess features not in §2?

---

## 9. Sources you may use

You **do not** have the Djinn repository. **§2 is the system.** External primary sources (docs, papers, issues, code of **incumbents and candidate workloads**) are in scope.

You may use public Sprite/PyTorch/Ray/Monarch/NDIF/vLLM/PySyft/AWS/NVIDIA/Modal documentation as in any literature review. You may **not** “look up Djinn on GitHub” and replace §2 with a different fork or old OSDI prose.

---

## Final instruction

Optimize for a decision that stops another year of mechanism-without-workload. Be willing to conclude 0x20 is a clean executable spec and **unnecessary**. Be willing to name **one** real episode if and only if G1–G6 hold against a competent actor. Do not retry the 22 Aug Tensor Process hunt. Do not occupy the empty set by requiring a trust model 0x20 does not implement. Do not invent Djinn capabilities beyond §2.
