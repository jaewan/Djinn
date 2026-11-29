# First H100 actual13B replay — qualified; one exploratory pilot complete

H100 functional qualification passes **136/136** independent checks at cuts
1/10/20/30/39. Each timing arm's qualification and pilot passes **74/74**;
the independent three-arm comparison is accepted. Djinn is slower at every cut
in this single ordered block. These are exploratory observations, not a
statistically established speedup, an application-optimality claim or a full
publication campaign. No additional trial or runtime optimization followed.

## Source and environment

Starting clean integration checkout and remote ref:
`655ecab8fe017347d7990b74edc53826d0bff534` (`asplos-resubmission`).
Local topic branch: `h100-first-replay`. Portability implementation:
`6f6a2bfd16adb52a6196ee35d90e233b8f1ede77`; initial preparation record:
`a1c5306283695227dc1fbbe76de45d4d7134dac2`. All successful GPU acquisitions use
the clean frozen commit **`79c408e5ca07c85bcb14dc30a157d0ea48d3e91b`**, which
adds the bounded driver-query correction described below. This result record
is a subsequent documentation commit. Integration/main and remote refs were not
modified. No runtime file under `djinn/` differs from the starting snapshot.

The selected exclusive guard now requires host-resolved cache/lock paths and a
physical GPU UUID, rejects foreign processes/MIG, retains timeout and owned-group
cleanup, and records final census failure. H100 preparation derives bounded VMU
ratios from live hardware. The new CPU audit wrapper seals the existing functional
reader with reference identities required by timing admission. Historical receipts,
numerical tolerances, deterministic inputs and complete-output semantics are intact.

Python **3.11.16**, torch **2.8.0+cu128**, torchvision **0.23.0+cu128**,
Transformers **4.44.2**, FP16 weights/eager attention/no KV. Isolated environment:
`/mnt/djinn-replay/venv`. All 23 direct dependency pins match; all 65 resolved
packages pass dependency checking. Exact resolved inventory and installation logs:
`/mnt/djinn-replay/artifacts/environment-freeze.txt`, `environment.json` and the
adjacent installation logs. No broad historical requirements were installed.

CPU validation: documented checkout tests **73 + 31 subtests**; focused actual
and timing packages **200 + 170 subtests**; final H100 profile checks **13**;
exclusive guard **10 + 2 subtests**, repeated successfully after the query fix.
Counts overlap, and no full suite ran. Clean-checkout smoke verifies 15 entrypoints
and 167 source imports without initializing CUDA, including at the acquisition
commit. Initial checks are under `/mnt/djinn-replay/artifacts/`; query-fix checks
and smoke are preserved in the failed-attempt directory below.

## Hardware and resource profile

NVIDIA H100 80GB HBM3, UUID `GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`, driver
`580.178.04`, MIG disabled. NVIDIA CLI reports 81,559 MiB total and 81,079 MiB
free when idle (480 MiB reserved). CUDA's reported allocatable total is
85,017,493,504 bytes. This distinction is recorded; the larger CLI total was
used to conservatively bound Data/Stack ratios. Driver CUDA capability 13.0
does not change the wheel runtime 12.8. Initial and final compute censuses empty.
No driver/MIG setting changed and no foreign process was terminated.

Host: Xeon Platinum 8481C, 26 logical CPUs, approximately 230 GiB RAM / 227 GiB
initially available, no swap. Existing blank attached storage was provisioned
at `/mnt/djinn-replay`; approximately 252 GiB remains after the captures. See the
initial preparation record for filesystem UUID/remount details. No infrastructure
was purchased. The evidence is on local storage, not an independent-device backup.

Frozen limits: Text 26 GiB; Data/Stack ceilings 3/2 GiB; no ring; observed GPU
limit 38 GiB plus 4 GiB free headroom; worker/client host limits 64/4 GiB;
512 MiB private host-state capacity; 32 GiB evidence per capture. H100 preparation
also checks 72 GiB available RAM and 96 GiB free evidence disk. These are bounded
gates rather than OS reservations. The successful preparation records actual
hardware and modeled capacities in `prepare/hardware_profile.json`.

| Pilot arm | Guard-sampled GPU peak, MiB | Client RSS high-water, bytes | Worker RSS high-water, bytes |
|---|---:|---:|---:|
| Recompute | 27,144 | 1,856,524,288 | 10,661,011,456 |
| Retained | 27,786 | 1,856,598,016 | 10,661,339,136 |
| Djinn | 29,610 | 2,420,293,632 | 28,182,814,720 |

Sampled GPU peaks are not continuous campaign maxima. Worker-reported/reset-sensitive
CUDA peaks remain separately recorded in `facts.json`. All ten successful GPU
guards exit 0, observe no foreign CUDA processes, finish with empty GPU censuses,
and confirm owned-group cleanup. Resource observations do not establish a general
capacity advantage.

## Checkpoint, input and qualifications

Owner-supplied credential access succeeded after the initial missing-key refusal.
Only the requested ten files of `meta-llama/Llama-2-13b-hf` revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1` were downloaded:
26,034,162,834 bytes in 73.799 seconds. Receipt:
`/mnt/djinn-replay/artifacts/download_v2/result.json`. Snapshot:
`/mnt/djinn-replay/cache/huggingface/hub/models--meta-llama--Llama-2-13b-hf/snapshots/5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`.
Fresh preparation independently verified full payload hashes, headers, index,
geometry/configuration and tokenizer. All acquisitions verify pre/post identity.
Full file hashes are in `prepare/scope.json` and closure `facts.json`.
Credentials are excluded from source snapshots, logs and capture manifests.

The unchanged deterministic fixture has BOS1 plus frozen paragraph IDs repeated
and truncated to 2047 further tokens; donor changes only the final ID modulo
32000. This is current-build mechanism revalidation, not recovered historical
cloud inputs or application-quality evidence. Compact JSON SHA256 identities:

- Recipient IDs: `74d85f2d6a1780f30566831bbff7a5ea4ba2791ef941b895db7d59c22f60f36d`.
- Donor IDs: `84ba45ea66bb4ed9c287b2cd2d5e39052cf18084032d57fd66ea77d26270c2b8`.
- Complete input structure: `5eac3dc92a466fda2db16b59fe6c568ca7eaef6f9125b2b5b55c7ffac5282f56`.

The short cut10 control passes **32/32**, then the five-cut native/public matrix
passes **136/136**, including exact native repeats, nonzero donor intervention,
identity-after-intervention, full/suffix execution, physical state and cleanup.
Both retained implementations park 30,451,712 bytes per cut and release device
state while parked. The capable baseline keeps its authoritative pinned host
image after restore; Djinn releases that tier. Cleaned inert lease metadata is
explicitly observed, not misreported as a live tensor or an empty registry.

Timing qualifications subsequently pass **74/74 per arm**. The independent
reader is unchanged, SHA256
`24c7c08de2ad38f9cc3d98f42a5f7e702e4ab89fe3694091b55665c225200395`.
There was no tolerance relaxation, output projection, weaker baseline or numerical
retry. The recompute donor-forward shortcut is qualified against the sealed
intervention oracle for this same-prefix/final-token fixture. Output memoization
is disabled equally: this remains an uncached execution-policy microbenchmark.

## Measured pilot

Exactly one prospective block: recompute → retained → Djinn. Each arm receives
one complete cut10 warmup before its five ordered cases. All outputs are complete
`[1,2048,32000]` FP32 CPU-client logits, 262,144,000 bytes each. Each episode holds
five owning CPU outputs through close; evidence writes/hashes follow close.
Downloads and unrelated CPU work were absent during episodes; setup/reference
hashing and independent audits were serialized outside timing. The ten-second
query timeout did not change the 900-second acquisition deadline.

| Completed layers | Recompute episode, s | Retained episode, s | Djinn episode, s | Djinn / retained |
|---:|---:|---:|---:|---:|
| 1 | 2.572676 | 2.595277 | 9.793775 | 3.774 |
| 10 | 2.549690 | 2.415747 | 9.621816 | 3.983 |
| 20 | 2.563590 | 2.266507 | 9.450990 | 4.170 |
| 30 | 2.562418 | 2.127964 | 9.315970 | 4.378 |
| 39 | 2.569110 | 1.992898 | 9.184939 | 4.609 |

All three pilot audits pass **74/74**, including 90 full outputs with warmups;
the independent three-arm gate accepts common source/specification and arm order.
Djinn/recompute episode ratios are 3.575–3.807. This is a negative single-block
observation, not a statistical estimate: cuts are not independent replicate trials,
and fixed arm order does not remove drift. No causal overhead attribution or
restoration of historical speedup claims follows. Do not infer H100 performance
from A40 results or turn this into an unrequested optimization campaign.

## Preserved exception and evidence

The first native launch at `a1c5306` was stopped by its guard after a three-second
`nvidia-smi` query timeout, before any saved model output or actor GPU observation.
The child was terminated, its owned group cleared, and the final GPU census was
empty. The raw failure remains under `/mnt/djinn-replay/runs/h100_first_v1`.
Four subsequent read-only query observations took 2.557 / 5.526 / 2.597 / 2.572 s.
Commit `79c408e` sets a finite ten-second query bound; no acquisition deadline or
scientific criterion changed. A fresh preparation/control/matrix under that
source supplied all successful evidence. No failed capture was rewritten.

Successful root: **`/mnt/djinn-replay/runs/h100_first_v2`**.

- `execution-plan.json`, `execute_bounded.py` and every `*.command.json` record
  the prospective order, exact absolute commands and subprocess environment.
- `prepare/`, `control_{native,public,audit}/`, `allcuts.json`,
  `allcuts_{native,public,audit}/`: pinned input/resource preparation and native
  references, full functional captures and sealed independent reductions.
- `timing_specs/{qualify,pilot}.json`, `qualify_{recompute,retained,djinn}/`
  and corresponding `_audit/`: qualification and sealed per-arm admission.
- `pilot_{recompute,retained,djinn}/` and corresponding `_audit/`,
  `comparison/comparison.json`: accepted exploratory comparison. Adjacent
  `*.guard.{log,status.json,census.jsonl}` preserve launch/cleanup evidence.
- `execution-completion.json`: exactly one completed block. Each acquisition and
  audit has its own executed-source snapshot and seal. Both attempt roots also
  receive an outer seal; closure receipts are stored separately.

Closure: **`/mnt/djinn-replay/runs/h100_first_closure_v1`**, including `facts.json`
with full scope hashes, input/checkpoint identities, output counts and resources.
Actual full-output inventory is **270 tensors / 70,778,880,000 tensor bytes**:
15 control + 75 functional + 90 qualification + 90 pilot. The earlier estimate
of 255 omitted the 15 positive-control outputs; all were retained and all capture
budgets passed. Extra diagnostic state tensors and serialization overhead are
separate from that raw-logit byte count.

The selected H100 actual13B hardware gate is now closed. Other original-model
families, historical submitted identities, and publication-level replication
design remain separate work. This assignment stops after its one bounded pilot;
no full publication campaign or manuscript change was launched, and no executable
publication-campaign command is asserted without a prospectively specified design.
