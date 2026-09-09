# Prospective diffusion fallback structural screen v1

Status: **FROZEN** 2026-08-18, before any diffusion implementation, any Djinn
diffusion run, and any measurement of any arm.

Predecessors: the fallback was selected independently in
`experiments/asplos_application_selection_protocol_v1.md`
(SHA-256 `d8595ee5c916c0f15a904cc46ffb14a53f7b2d16088caa69393e5adf6948a9ef`) as
candidate C5 #14, before activation intervention was demoted. It is not a
replacement chosen after the primary failed.

## 0. Why this screen exists

Activation intervention was demoted by T4 because a 169-line Ray actor matched
Djinn's capability. Moving to a second workload is only legitimate if that
workload is screened *before* implementation against the same standard that
killed the first — otherwise this becomes a search for a workload that flatters
the mechanism.

The question is **not** "can Djinn run diffusion?" It is:

> Does PyTorch-transparent remote state provide a measurable advantage that
> neither a specialized diffusion service nor a competent Ray composition obtains
> cheaply?

## 1. Structural questions, answered before any implementation

1. Is private mutable state substantial **relative to shared model state**?
2. Does it persist across **independently chosen** edits?
3. Does the next request depend on **observing** the prior result?
4. Is recomputation expensive?
5. Would moving the state materially affect latency, traffic, or safe GPU sharing?
6. Can existing diffusion systems already retain it?
7. Can a competent Ray actor reproduce the lifecycle in similarly small code?
8. Does the application exercise LazyTensor's PyTorch-transparent path, or only
   fixed remote methods?

Question 1 is answered by measurement before anything is built, because the
activation screen's analogue — 0.63% to 5.05% of weights — is what made the first
workload's opportunity small. Question 7 is answered by *writing the actor*, as in
T4, not by assertion.

## 2. Kill criteria, frozen before implementation

Diffusion is **demoted immediately** if any of these holds:

- **K1** the persistent editable state is again negligible relative to model state;
- **K2** the workflow can be bundled before seeing intermediate outputs;
- **K3** a specialized incumbent provides equivalent adaptive server-side state;
- **K4** a Ray actor matches the capability and lifecycle at comparable effort;
- **K5** the consequential execution uses only fixed model methods;
- **K6** there is no defensible natural idle or sharing scenario;
- **K7** a simple analytical bound shows transfer or recomputation cannot
  materially affect the endpoint.

K4 is the criterion that killed activation intervention. It is applied the same
way here: by building the actor first.

## 3. Continue only on a structural advantage, established before performance

At least one of these must hold, demonstrated rather than argued:

- large evolving latent or activation state;
- expensive prefix or trajectory recomputation;
- independent adaptive requests;
- significant avoided transfer;
- meaningful session concurrency;
- PyTorch operations that **vary between edits** and cannot be reduced to a small
  fixed RPC interface.

The last item is the one that would distinguish diffusion from activation
intervention: if each edit needs a different tensor program, a fixed actor method
surface cannot express the workload and the transparency argument becomes
structural rather than syntactic.

## 4. Order of work, fixed

1. Audit specialized incumbents (diffusers pipelines, ComfyUI-style graph
   servers, hosted image services) for adaptive server-side latent retention.
2. Build the strongest Ray actor arm and freeze its interface and accounting.
3. Quantify, without Djinn: private-state size against model size,
   recomputation cost, transfer volume, adaptive boundaries, natural idle,
   concurrency opportunity, and Djinn route coverage.
4. Apply §2. If any kill criterion fires, stop before performance work.
5. Only then implement or tune the Djinn arm.

Djinn is implemented **last**, deliberately, so the screen cannot be shaped
around what Djinn happens to do well.

## 5. If diffusion also fails

Stop searching for workloads. Two independently selected applications losing the
same generic capability comparison would be strong evidence that
application-state persistence is not the ASPLOS contribution, and the honest
response is to return to a direct evaluation of the original transparent-PyTorch
GPU-disaggregation thesis — broad compatibility, cache-equivalent Ray baselines,
real remote execution, end-to-end performance — rather than adding further
lifecycle machinery.

## 6. Out of scope during this screen

`__torch_dispatch__` capture redesign; broad operator certification; Dynamo
integration; SRG reconstruction; multi-GPU scheduling; dispatcher work unrelated
to the selected paths; paper-performance prose.
