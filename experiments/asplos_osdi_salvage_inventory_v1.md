# OSDI salvage inventory v1

**Date:** 2026-08-21  
**Schema:** `experiments/asplos_osdi_salvage_inventory_schema_v1.md` (frozen first)  
**Draft scored:** compiled OSDI'26 #429 from `OSDI_Paper/main.tex`  
(`Texts/Abstract`, `Sec1_Introduction`, `Sec2_Motivation`, `Sec3_DesignSpace`,
`Sec5_Implementation`, `Sec6_Evaluation`, `Sec7_Discussion`).  
`Texts/Sec4_Design.tex` is **not** in the compiled draft (`main.tex` comments
it out) and is not scored.  
**Reviews:** `OSDI_Paper/reviews.txt`  
**Status:** draft-sourced matrix + one decision. **Not a paper result. Not a
submit authorization.**

Venue R0 remains independently blocking: the official retraction artifact is
still not in this repository.

## Decision

**`NO_DEFENSIBLE_ASPLOS_CORE`**

Scoring the compiled draft's load-bearing assertions — not reconstructed
ASPLOS-era axes first — still yields no claim that satisfies all seven
go/no-go tests against G4, H-LT1, EI-all-buffers, the torchvision census, and
a competent baseline.

Do not implement an effect scheduler, draw a second catalog, or start two-host
work to rescue this.

## How this file is built

1. Extract every load-bearing assertion from the compiled draft, in paper
   order.
2. Map each onto a required schema axis (or an extra eval row).
3. Fill the schema columns. Do not invent a new thesis to fill a KEEP cell.
4. Apply the seven go/no-go tests. Emit one decision.

Status is the salvage verdict for that **OSDI assertion**, not an order to
delete code.

## Draft claim extraction (compiled paper order)

### Abstract

| ID | Assertion | Axis | Status |
|---|---|---|---|
| A1 | Tensor Process segments VRAM into three semantically defined, shareable, swappable segments | 5, 6, 8 | **NARROW** architecture; **WITHDRAW** as demonstrated automatic segmentation |
| A2 | SRG automatically classifies tensors into those segments | 1, 8 | **WITHDRAW** |
| A3 | 70B-parameter models on a 24 GB GPU with 3.2× vs synchronous offloading | 10, 12 | **WITHDRAW** on this tree (ring audit: zero params) |
| A4 | Zero-overhead dormancy; multiplex interactive sessions | 6, 12 | **NARROW** 64 MiB explicit; **WITHDRAW** paper scope |

### Introduction (`Sec1`)

| ID | Assertion | Axis | Status |
|---|---|---|---|
| I1 | Interpose at PyTorch dispatch; user code sees local GPUs | 1, 11 | **WITHDRAW** as universal; **NARROW** declared export subset |
| I2 | Text = shared immutable weights, O(1) dedup | 5 | **KEEP** as systems fact; **WITHDRAW** as SRG/certificate novelty |
| I3 | Data = private KV / session state, unit of swap | 4, 6 | **NARROW** explicit persist; **WITHDRAW** automatic KV parking |
| I4 | Stack = ephemeral activations, watermark reset | 8 | **WITHDRAW** as public automatic lifecycle |
| I5 | Skip-end ring + dual-stream pipelining recovers local performance over PCIe | 9, 10 | **WITHDRAW** (not on capsule path) |
| I6 | Compact arenas 300 MB → 64 MB; 80 agents vs baselines OOM at 48 | 12 | **WITHDRAW** (not in `Sec6`; D already noted) |
| I7 | Hierarchical idle signals including `LangChain.Tool.run()` | 4, 6 | **WITHDRAW** (`python_effects_unprovable`) |
| I8 | Zero-copy output skeletonization / RemoteRefStubs; 99.7% read-back reduction | 9 | **WITHDRAW** as 99.7% result; handles exist as architecture |
| I9 | 3.1× multi-model switching vs pinned; 100% reliability where batch engines fail | 10 | **WITHDRAW** |
| I10 | Deep-layer breakpoints strictly faster than stateless recompute (Layer 30+) | eval | **NARROW** / unreproduced vs NNsight |
| I11 | 2–3 ms virtualization tax is negligible for stateful sessions | 10 | **NARROW** loopback tax, not a core |

### Motivation (`Sec2`)

| ID | Assertion | Axis | Status |
|---|---|---|---|
| M1 | Notebook 70B debugging locks HBM+compute during think time | 4, 6 | Motivation only. Phase-1 census: insufficient population |
| M2 | Agent Reason→Act→Observe must keep KV across tool I/O | 4 | **WITHDRAW** as population thesis |
| M3 | Decouple memory residency from compute entitlement; space-share VRAM and time-share compute at sub-ms | 6, 10, 12 | **WITHDRAW** at paper scope |

### Design (`Sec3`; this is the compiled design, not unused `Sec4`)

| ID | Assertion | Axis | Status |
|---|---|---|---|
| D1 | Client does no GPU computation; intercepts dispatch into an SRG | 1, 2 | **NARROW** CPU client exists; **WITHDRAW** universal SRG capture |
| D2 | Meta-simulator derives a deterministic Memory Plan; admit only if resources are guaranteed; zero fragmentation | 7 | **WITHDRAW** as SRG/meta-sim path. Capsule has a narrower contract |
| D3 | Rule 1: `parameters()`/`buffers()` → Text | 5, 8 | **NARROW** as a naming convention. Census/all-buffers: not a density win under full-model SGD |
| D4 | Rule 2: LazyTensor handle refcount distinguishes Data from intermediates | 4, 8 | **WITHDRAW** (D demanded a correctness argument; H-LT1 F4; automatic lifecycle off) |
| D5 | Rule 3: remainder → Stack | 8 | **WITHDRAW** as automatic |
| D6 | Materialization triggers make this correct for arbitrary Python | 1 | **WITHDRAW** (census Dropout/Bernoulli/detection; CLIP fail-closed; export subset) |
| D7 | Client memory is O(active frontier) via liveness pruning | 2 | Unmeasured at paper scope; not a core |
| D8 | Plan cache keyed by fingerprint/shape/phase; decode hits <0.5 ms | 10 | **WITHDRAW** as contribution (`Sec6` GPT-2: 4%) |
| D9 | Safety-by-admission; no speculative `cudaMalloc` on the critical path | 7 | **NARROW** on StorageGraph plants; **WITHDRAW** as SRG scheduler |
| D10 | Graph fission at semantic min-cut; tiered cut-set promotion (arena / VRAM slab / async spill) | 6, 10 | **WITHDRAW** (not on measured TP path) |
| D11 | Model Switch Coordinator + request coalescing for multi-model restore | 5, 10 | **WITHDRAW** (unmeasured here; D: cache vs semantics) |
| D12 | Proactive swap on explicit / LangChain / 200 ms timeout; 64 MB arena ~3 ms; 20 GB KV ~800 ms | 4, 6 | **WITHDRAW** automatic; **NARROW** C3 64 MiB explicit |
| D13 | Adaptive text virtualization: pin early layers, skip-end ring stream the rest; 24 GB runs 140 GB | 10, 12 | **WITHDRAW** (ring audit) |
| D14 | Single CUDA context; 80 arenas = 5.1 GB vs 24 GB of 300 MB contexts | 12 | **WITHDRAW** as 80-session result. One worker context is a systems fact |
| D15 | Trusted cluster; no MIG/enclave isolation | scope | Honest scope. Not a contribution |

### Implementation (`Sec5`)

| ID | Assertion | Axis | Status |
|---|---|---|---|
| P1 | 22 kLoC PyTorch extension; no user model-code modification; 2,000+ ops via `__torch_dispatch__` | 1, 11 | **WITHDRAW** (G4 more SLOC than Ray; H-LT1; census) |
| P2 | Ghost load: monkey-patch `from_pretrained`; fingerprint alias; 70B load in ms with zero network | 2, 5 | **WITHDRAW** as 70B result. Shared Text tokens exist for small pinned models |
| P3 | Binary protocol <0.5 ms vs pickle 3–4 ms | 9 | **NARROW** local encoding; EI TCP often faster end-to-end |
| P4 | Signal hierarchy + 32 GB host swapfile at ~24 GB/s | 6 | **WITHDRAW** as public automatic path |
| P5 | FP16 check `‖y−y_ref‖∞ < 10⁻³`; 500 ms heartbeat reclaims Data and Stack lock | 7 | **NARROW** plants. Sessions do not survive CUDA worker restart (ledger) |
| P6 | `BARRIER` nodes: pause, inspect/patch Data, resume | eval / 1 | **NARROW** C2a DistilGPT-2; not vs NNsight |

### Evaluation (`Sec6`) — loopback H100/L4 as written

| ID | Assertion | Status |
|---|---|---|
| E1 | 3.1× median vs PyTorch Pinned; 7.2× vs pageable; 56% higher throughput; vLLM crashes | **WITHDRAW** |
| E2 | Ring sensitivity 3.07–3.13× at 20–40 GB; 100% reliability | **WITHDRAW** |
| E3 | Llama-2-70B on L4: 3.21× TTFT vs HF Accelerate; 23 GB/s; GPU-Only and DeepSpeed OOM | **WITHDRAW** |
| E4 | Llama-2-13B resume: faster than recompute by Layer 30; 5.6–66.5 ms | **NARROW** |
| E5 | OS tax ~2–3 ms; 11.8% on Llama-2-7B | **NARROW** |
| E6 | Plan cache 91% hit; 4% GPT-2 speedup | **WITHDRAW** as contribution |
| E7 | Serverless baseline named, no numbers | **WITHDRAW** (Reviewer D) |
| E8 | 80 concurrent agents — asserted in Abstract/Intro, **absent from `Sec6`** | **WITHDRAW** |

### Discussion / conclusion (`Sec7`)

| ID | Assertion | Axis | Status |
|---|---|---|---|
| R1 | Unlike DGSF/rCUDA, Djinn manages private session state (stateful serverless) | 4, 7 | **WITHDRAW** exclusive novelty (EI-cert/G4 given equal information) |
| R2 | Unlike Pensieve LRU, Tensor Process parks thousands of idle agents | 6, 12 | **WITHDRAW** |
| R3 | Unlike Clockwork/AlpaServe, multiplex mutable session state not just immutable models | 4, 5 | **WITHDRAW** at paper scope; sharing frozen weights is a systems fact |
| R4 | Unlike SpotServe, swap is proactive/semantic not reactive | 6 | **WITHDRAW** automatic path |
| R5 | Architectural proof: no compromise between cluster efficiency and interactivity | headline | **WITHDRAW** |

## Required axis matrix (schema columns; claims quoted from the draft)

### 1. Transparent PyTorch programming

| Field | Content |
|---|---|
| Claim | `__torch_dispatch__` on a virtual remote device; LazyTensor + SRG; “no modifications to user model code”; “over 2,000 PyTorch operators automatically”; “correctness for arbitrary Python programs” (`Sec1`, `Sec3` D6, `Sec5` P1). |
| Problem | Notebook/agent code should not become a custom RPC service. |
| Mechanism | Historical: LazyTensor/SRG. Current: strict `torch.export` capsule over a declared program. |
| Current implementation | Capsule is on the TP path. Universal interception is not. |
| Application | Draft: Jupyter 70B and LangChain agents. Measured: GPT-2-XL, DistilGPT-2, ResNet, WRN AdaBN; word-LM refused. |
| Strongest baseline | NNsight; Ray actor wrapping the same module. |
| Current evidence | C2a/C2c; capsule export; census 13/16 `UNSUPPORTED`. |
| Contradictory | H-LT1 F4; G4 Djinn SLOC 41 vs Ray 26 and 33 vs 12; census Dropout/Bernoulli/detection; CLIP fail-closed. |
| Status | **WITHDRAW** as headline. **NARROW** “declared exportable subset.” |
| Repair cost | New application class + EI programmability study. Forbidden as universality/effects reopen. |
| Paper role | Omitted as headline. Reviewer C called this the real contribution. |

### 2. GPU-free client execution

| Field | Content |
|---|---|
| Claim | “The Client performs no GPU computation”; ghost load on `meta`; laptop defines what to compute (`Sec3` D1, `Sec5` P2). |
| Problem | Interactive users should not need the model in client RAM/CUDA. |
| Mechanism | Client library + RPC. Current A40 path: CPU torch client to GPU worker. |
| Current implementation | Yes for C1a/C1b. Ghost `from_pretrained` 70B handshake is not the sealed path. |
| Application | Pinned GPT-2-XL forward, not the 70B notebook. |
| Strongest baseline | CPU Ray/gRPC client to a GPU actor or model server. |
| Current evidence | C1a 6.748× env bytes; C1b 1,220 ms median join+forward. |
| Contradictory | Any remote server has a CPU client; EI TCP often faster. |
| Status | **NARROW**. Fails go/no-go 3–4 as a core. |
| Repair cost | EI CPU-client vs Ray-client. Not sufficient alone. |
| Paper role | Supporting, if a core existed. |

### 3. Remote tensor/storage identity

| Field | Content |
|---|---|
| Claim | RemoteRefStubs / skeletonized handles so bytes move only on materialization (`Sec1` I8). Compiled draft does not define StorageGraph versions; that is later implementation. |
| Problem | Interactive loops must not pull full tensors on every RPC. |
| Mechanism | Draft: RemoteRefStubs. Current: StorageGraph ids/versions/alias groups. |
| Current implementation | Handles/identity on M0/P2. 99.7% figure unsealed. |
| Application | Explicit 64 MiB transform; not natural agent KV. |
| Strongest baseline | Ray object refs; NNsight handles. |
| Current evidence | M0 23/23; publication v2. |
| Contradictory | G4/EI-cert reproduce fencing/staging/receipts given the same metadata. |
| Status | **WITHDRAW** exclusive novelty and 99.7%. **NARROW** packaging. |
| Repair cost | None that creates uniqueness. |
| Paper role | Architecture / omitted as headline. |

### 4. Stateful adaptive execution

| Field | Content |
|---|---|
| Claim | Notebook cells and Reason→Act→Observe keep KV/weights across idle; hierarchical signals (`Sec1` I3/I7, `Sec2` M1–M2, `Sec3` D12). |
| Problem | Stateless serving flushes KV; dedicated GPUs waste think time. |
| Mechanism | Data-segment persistence + phase signals. |
| Current implementation | Explicit persist/parking cells. Automatic lifecycle disabled. |
| Application | Phase-1 census K2/K3/K4/K7. AdaBN is a fixture. |
| Strongest baseline | Ray actor with retained tensors; vLLM prefix cache for the LLM slice. |
| Current evidence | C2b five-round 64 MiB; Phase-1 census. |
| Contradictory | Private state small, pre-bundleable, or cheaply retained by an actor. |
| Status | **WITHDRAW** as population thesis. |
| Repair cost | Another workload search is forbidden. |
| Paper role | Motivation only. |

### 5. Weight/artifact sharing

| Field | Content |
|---|---|
| Claim | Text is global read-only; one physical copy mapped into every process of the same architecture, O(1) (`Sec1` I2, `Sec3` Text heading). Ghost fingerprint aliases 70B in milliseconds (`Sec5` P2). |
| Problem | Per-session clones waste VRAM. |
| Mechanism | Draft: pointer alias of Text. Current: content-bound shared Text. |
| Current implementation | Gate 4 ResNet-18; AdaBN WRN unique-R sharing. Not 70B ghost load. |
| Application | Multi-session replica of one frozen trunk. |
| Strongest baseline | One GPU actor / model server holding weights; `named_buffers ∪ requires_grad` for private D. |
| Current evidence | EI shared Text token match; B4 clone-vs-share; `ALL_BUFFERS_TIE`. |
| Contradictory | Certificate not required for AdaBN partition; census full-model SGD ties all-buffers. Reviewer D: Clockwork/AlpaServe already keep weights resident. |
| Status | **KEEP** as a systems fact. **WITHDRAW** as SRG/certificate novelty. Fails go/no-go 3 as core. |
| Repair cost | Documentation only. |
| Paper role | Supporting fact, not headline. |

### 6. Parking and reclamation

| Field | Content |
|---|---|
| Claim | Zero-overhead dormancy; idle Data in host RAM; 200 ms timeout / Tool.run / explicit; 64 MB ~3 ms restore (`Abstract` A4, `Sec3` D12). |
| Problem | Idle interactive sessions must not pin HBM+compute. |
| Mechanism | Phase-directed Data swap. |
| Current implementation | C3 on explicit 64 MiB. Ring/70B: zero parameters bound. Automatic lifecycle not public. |
| Application | 64 MiB fixture; not 70B notebook or 20 GB KV. |
| Strongest baseline | Actor `.cpu()` / `__del__`; InferCept (B asked; unsupported here). |
| Current evidence | C3 12.739 ms restore vs 684 ms client offload. |
| Contradictory | Ring audit; Phase-1 census; parking value screen. |
| Status | **NARROW** tiny explicit tensor. **WITHDRAW** zero-overhead / thousands of agents / 20 GB KV. |
| Repair cost | Physical 70B remeasure is a different paper. |
| Paper role | Omitted as headline. |

### 7. Lifecycle and failure recovery

| Field | Content |
|---|---|
| Claim | Meta-sim Memory Plan; admit only if `V_stack + P_stack ≤ cap`; heartbeat 500 ms reclaims Data and Stack lock (`Sec3` D2/D9, `Sec5` P5). |
| Problem | Oversubscription must not OOM; dead clients must not leak. |
| Mechanism | Draft: plan-driven scheduler. Current: session/generation, receipts, 2D publication. |
| Current implementation | TP path LOCAL_LOOPBACK. Sessions do not survive CUDA worker restart. |
| Application | Crash plants on fixtures. |
| Strongest baseline | EI-cert with same D/R + `request_id`; Ray+WAL (G4). |
| Current evidence | Capacity-crash ack-loss; G4 matrix. |
| Contradictory | EI-cert ties ack-loss and BN isolation; G4 guarantee parity. |
| Status | **WITHDRAW** exclusive novelty. |
| Repair cost | Two-host validates plumbing, not uniqueness. |
| Paper role | Architecture. |

### 8. Alias and mutation fidelity

| Field | Content |
|---|---|
| Claim | SRG Rules 1–3 classify Text/Data/Stack from unmodified PyTorch; framework sees tensor intent (`Sec3` D3–D5). |
| Problem | Page-level VM cannot distinguish weights, KV, activations. |
| Mechanism | Historical SRG/LazyTensor. Current: export decomposition + alias groups. |
| Current implementation | Capsule alias groups on exportable graphs. LazyTensor is not authority. |
| Application | WRN AdaBN buffers; H-LT1 view programs. |
| Strongest baseline | Native PyTorch; explicit buffer lists. |
| Current evidence | AdaBN isolation; H-LT1 P2/P3. |
| Contradictory | H-LT1 F4 view mutation does not reach base; Rule 2 never given D’s correctness argument; census no material D shrink. |
| Status | **WITHDRAW** SRG/LazyTensor story. Capsule fail-closed is **NARROW** correctness. |
| Repair cost | Effects-closure audit was the killed branch. |
| Paper role | Omitted as headline. |

### 9. Network-request reduction

| Field | Content |
|---|---|
| Claim | Dual-stream PCIe overlap; skeletonization reduces read-back 99.7%; binary protocol <0.5 ms vs pickle (`Sec1` I5/I8, `Sec5` P3). |
| Problem | Naive paging / eager tensor return is unusable. |
| Mechanism | Ring + DMA/compute streams + stubs. |
| Current implementation | Loopback RPC. No sealed two-host. Ring not on 70B path. |
| Application | Unmeasured on physical net for the capsule. |
| Strongest baseline | EI TCP / Ray RPC. |
| Current evidence | Loopback EI latency (often EI faster). |
| Contradictory | Equal-information TCP; two-host not authorized after effects kill. |
| Status | **WITHDRAW**. |
| Repair cost | Physical net without a surviving thesis is not authorized. |
| Paper role | Omitted. |

### 10. Latency and throughput overhead

| Field | Content |
|---|---|
| Claim | 3.1× / 56% throughput Zipf 3×7B on H100; 3.21× TTFT 70B/L4; 2–3 ms OS tax (`Sec6` E1/E3/E5). |
| Problem | Interactive latency under oversubscription. |
| Mechanism | Ring residency + skip-end streaming. |
| Current implementation | **Not** on the measured TP/capsule path. Ring audit: 0 parameters. |
| Application | H100/L4 numbers are not resealed on this A40 tree. |
| Strongest baseline | Pinned `.to('cuda')`, HF Accelerate, vLLM; D also named Clockwork/AlpaServe. |
| Current evidence | Draft `Sec6` text only. |
| Contradictory | Ring audit; EI TCP; D: caching vs semantic scheduling. |
| Status | **WITHDRAW**. Repair is a different paper. |
| Repair cost | Physical deployment + honest cache baseline; deadline-infeasible as rescue. |
| Paper role | Historical OSDI eval; omitted from ASPLOS. |

### 11. Application adapter cost

| Field | Content |
|---|---|
| Claim | Drop-in PyTorch extension; no user model-code rewrite; monkey-patch `from_pretrained` (`Sec5` P1–P2). White-box persist requires no user code changes (`Sec6` E4). |
| Problem | Programmability vs service-specific APIs. |
| Mechanism | Interposition / export boundary. |
| Current implementation | Capsule + adapters. G4 counted trusted SLOC. |
| Application | word-LM, ASR (G4); H-LT1 programs. |
| Strongest baseline | Ray actor body. |
| Current evidence | G4 defeated (41 vs 26; 33 vs 12). |
| Contradictory | G4; H-LT1. |
| Status | **WITHDRAW**. |
| Repair cost | Cannot be documented away. |
| Paper role | Omitted. |

### 12. Multi-tenant density

| Field | Content |
|---|---|
| Claim | 80 agents vs OOM at 48; 80×64 MB = 5.1 GB arenas vs 24 GB of 300 MB contexts; thousands of idle agents parked; 70B on 24 GB (`Sec1` I6, `Sec3` D14, `Sec7` R2). |
| Problem | Pack idle interactive sessions. |
| Mechanism | Shared Text + parked Data + ring + one CUDA context. |
| Current implementation | C4a N=34 supported point (not density). AdaBN share-vs-clone is vs whole-model clone. |
| Application | Frozen v7 GPT-2-XL tool/decode; not 80 agents. |
| Strongest baseline | Shared-weight actor + all-buffers D; Clockwork/AlpaServe for weight residency. |
| Current evidence | C4a 20/20 at N=34; `ALL_BUFFERS_TIE`; census 0/16. |
| Contradictory | 80-agent claim is not in `Sec6`; ledger forbids A100/high-N density. |
| Status | **WITHDRAW**. |
| Repair cost | Forbidden hero revival. |
| Paper role | Omitted. |

## What the PC accepted (from `reviews.txt`)

Reviewers A/B/C bought the bundled draft thesis: transparent PyTorch
disaggregation for notebook and agent idle-and-burst sessions, Tensor Process
segments, automatic SRG classification, and the parking/oversubscription
numbers. Reviewer C: the contribution is making lifecycle decomposition work
on unmodified PyTorch, not the ELF-like taxonomy. That is I1/P1, already
**WITHDRAW**.

Camera-ready debts in the reviews are not salvage cores: SRG completeness (A,
D Rule 2), vLLM batching/KV (B), InferCept and a density graph (B),
Clockwork-class cache ablation (D), the missing 80-agent experiment (D).

## Go/no-go application

Closest candidates after scoring the draft:

| Candidate | Draft IDs | Fails |
|---|---|---|
| GPU-free / ghost client | D1, P2, C1 | 3, 4, 6 |
| Shared frozen Text | I2, D14 | 3, 5 (actors; `ALL_BUFFERS_TIE`) |
| Integrated identity + fencing | I8, D9, P5 | 3, 4 (EI-cert/G4) |
| White-box persist vs recompute | I10, E4, P6 | 3 (no NNsight), 6 (too thin), 7 |
| 70B ring / 80-agent density | A3, I6, E3, E8 | 2, 5, 7 |

**None keeps all seven.**

Reviewer C’s “real contribution” (unmodified PyTorch decomposition) fails
tests 2, 3, 5, and 6.

## Required effects-kill record

| Item | Record |
|---|---|
| AdaBN density | Falsified (`ALL_BUFFERS_TIE`) |
| Effects opportunity | Failed in the frozen full-model torchvision frame (`KILL_EFFECTS_NOVELTY`) |
| Automatic compiler effects | Not an ASPLOS contribution |
| Tensor Process | Architecture only (draft A1 retained as architecture, not as a demonstrated automatic classifier) |
| AdaBN | Mutation/isolation fixture |
| Shared frozen weights | Systems fact, not certificate value |
| `requires_grad`-only | Unsafe control |

The draft’s SRG Rules 1–3 are the historical classifier. They are not revived
by this inventory.

## What this does not decide

It does not delete the prototype. It does not forbid a later, separately frozen
research program outside ASPLOS. It does forbid treating this tree as an
ASPLOS'27 submission vehicle until a new schema and a new core exist—and none
is identified here.
