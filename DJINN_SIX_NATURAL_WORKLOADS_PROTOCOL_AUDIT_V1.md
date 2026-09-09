# Djinn six-natural-workload protocol audit v1

Date: 2026-08-15

Status: sealed diagnostic; not paper evidence and not an authoritative comparative experiment.

Artifact: `artifacts/asplos/six_natural_gate_r2_20260815_2aa8074_NONAUTHORITATIVE_PROTOCOL_AUDIT`

## Gatekeeper verdict

The workload survey is useful as a mechanism-discovery pilot, but it does not
satisfy the frozen protocol closely enough to support a paper claim. No Djinn
performance comparison is authorized. The negative compatibility decisions are
directionally informative; the reported counts must not be presented as final
experimental results.

## Observations (O)

O1. Five of six adapters executed ten application-derived boundaries on the
named NVIDIA A40. PyG TGN did not execute because the official JODIE Wikipedia
asset endpoint repeatedly timed out or reset; eight explicit HTTP/HTTPS retries
left zero-byte files. No substitute dataset was used.

O2. The diagnostic reducer reported 2/6 structural opportunities at the frozen
1 MiB threshold: the word-level LSTM retained 56,014,712 mutable device bytes and
Emformer online ASR retained 5,464,144. DQN retained 352,092, Stable Diffusion
retained 32,848, and BoTorch retained 5,700 bytes. TGN is unknown.

O3. Zero workloads were admitted by the current StateProgram contract. The
observed blockers were training transitions absent from StateProgram, dynamic
beam hypotheses and RNNT operators, diffusion model/scheduler control flow,
opaque simulator and replay state, unavailable TGN data, and SciPy/GP/QMC
control state.

O4. Only the RNN adapter attempted restoration from an explicit checkpoint.
Emformer, Stable Diffusion, and BoTorch performed independent deterministic
reruns. DQN deliberately reported an incomplete oracle because CartPole's full
environment state was opaque.

O5. The sealed diagnostic has summary SHA-256
`48b661c6cb47eab8dc003d380e8444dc8cd8d1c5820dfb5913a8a1340912079a`
and file-set manifest SHA-256
`368a12bc81f4f83a4d90af7ff7aae3b707cb21ac03b5f5262ae353e6eab5f54d`.

## Protocol deviations found by post-run red-team audit (O)

O6. The protocol is internally inconsistent about the acceptance seed: its
general execution section fixes `2026081501`, while its oracle section calls
`2026081511` the first acceptance seed. The runner used `2026081501`.

O7. The DQN adapter did not preserve the frozen tutorial action-selection
transition. It selected the greedy action directly instead of using the
tutorial's epsilon-greedy schedule. Its eleven-iteration loop retained the first
ten timings and excluded the eleventh, rather than excluding the first warm-up
transition.

O8. The protocol requires a pause/serialize/restore run from the same
pre-boundary snapshot. Independent deterministic replay is weaker and cannot be
counted as that oracle. Even the RNN checkpoint branch did not test a byte
serialization round trip or explicit alias/view signatures, so its label
`passed_pause_serialize_restore` is too strong.

O9. The protocol requires a complete state census at every boundary and defines
structural opportunity as state surviving at least five boundaries. The adapter
recorded only a final inventory. Therefore the 1 MiB results are snapshots, not
proof of five-boundary persistence.

O10. The Emformer receipt binds a clean `pytorch/audio` source checkout, but the
runtime imported the installed `torchaudio==2.8.0` wheel rather than code built
from that checkout. The public bundle execution is real, but source-to-runtime
identity is not established by the recorded source-tree hash.

O11. The BoTorch adapter uses genuine pinned public objects, but it reconstructs
a tutorial-like loop in the adapter and evaluates batches from two acquisition
functions per iteration. That is not clearly identical to the protocol phrase
"first ten completed sequential trials" and requires a prospectively explicit
boundary definition.

## Derivations (D)

D1. Because O6--O11 violate frozen execution, oracle, or census requirements,
the bundle is non-authoritative regardless of its clean reducer result. Artifact
integrity cannot repair construct validity.

D2. Because no workload passed both a complete native oracle and current
contract admission, the resident/Djinn/matched-actor campaign must stop. Running
it would measure altered or incomplete continuations.

D3. "Large model" does not imply "large movable continuation." Stable
Diffusion's immutable weights are substantial while its measured mutable latent
state is small; BoTorch is computationally expensive while its tensor
continuation is tiny. Benefit screening must census complete mutable state, not
use model size or runtime as a proxy.

## Interpretations (I)

I1. For these bounded adapters, Djinn's immediate natural-application bottleneck
is contract expressiveness and integration, not state-transfer throughput.

I2. The most promising mechanisms are explicit recurrent/streaming state in the
RNN and Emformer cases. Diffusion, simulator-driven RL, and closed-loop Bayesian
optimization need broader control-state treatment but offer little mutable
device state under these exact configurations.

I3. This purposive six-item sample establishes neither population prevalence nor
production benefit. Project popularity justified attention; it is not an
outcome measure.

## Hypotheses and required next study (H)

H1. A narrow registered-transition interface supporting recurrent inference and
training state may admit the RNN and Emformer mechanisms without weakening
Djinn's fail-closed ownership, version, and alias guarantees.

H2. The next protocol must choose one acceptance seed, define exact upstream
entry points and boundaries, require byte serialization/restoration plus complete
output/RNG/alias comparison, record per-boundary inventories, and bind imported
runtime modules to their pinned source or wheel hashes.

H3. Only workloads passing that corrected native gate should receive five-block
resident/Djinn/matched-actor measurements. Negative and protocol-incompatible
records remain in the denominator.
