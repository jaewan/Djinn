# Prospective diffusion fallback structural screen v1.1

Status: **FROZEN** 2026-08-18, before either arm was written and before any
measurement of any arm.

Supersedes `experiments/asplos_diffusion_fallback_screen_v1.md`
(SHA-256 `531186942390430588105705e1529cfa200f9d4d80d70f03498f57e22b8a94e4`),
which is **preserved unmodified** and produced no result.

## 0. Two corrections to v1

### 0.1 "A varying tensor program" does not by itself defeat an actor

v1 §3 ended with:

> ~~PyTorch operations that vary between edits and cannot be reduced to a small
> fixed RPC interface~~ — *withdrawn: it assumes actors expose fixed methods.*

A competent Ray actor need not expose `edit_color()` or `replace_latent()`. It can
expose one generic endpoint:

```text
execute(program, state_ids, inputs, request_identity)
```

where `program` is a serialized callable, an FX graph, or an operation graph,
under the **same trust model Djinn already assumes**. NNsight 0.6 demonstrates
exactly this strategy in production by serialising functions and classes by value.
A screen that compared Djinn only against fixed actor methods would be building a
straw baseline, and a reviewer would say so.

### 0.2 The replacement question is structural, not syntactic

> Can Djinn accept ordinary PyTorch tensor programs while preserving their state,
> aliasing, mutation, errors, identities, and adaptive behavior with **materially
> less application restructuring or runtime machinery** than the strongest generic
> **programmable** actor?

"Materially less" is made executable in §2 rather than left to judgement.

## 1. The strongest programmable Ray baseline, specified before implementation

The Ray arm is the most competent practical alternative consistent with Djinn's
own trust assumptions. It must provide:

- persistent model and editable state, server-resident;
- **named state references** with explicit identity;
- **generic per-edit program submission** — not a fixed method surface;
- adaptive request B constructed after observing request A;
- version and ownership validation;
- idempotent retry / receipt replay;
- expiration and explicit cleanup;
- native PyTorch execution where practical;
- **correct propagation of operation failures** to the client.

**Trust parity is mandatory.** Djinn executes application tensor programs on the
worker without sandboxing them, so the Ray arm may use `cloudpickle` or a
serialized graph on the same basis. Djinn must not receive an advantage from a
restriction its own execution model does not enforce. If the Ray arm is denied a
mechanism, the denial and its justification are recorded in the guarantee matrix.

## 2. K4 made executable

v1's K4 read "a Ray actor matches the capability and lifecycle at **comparable
effort**". That phrase is interpretive, and `djinn_g4_ray_substitution_accounting_v2.md`
§9.3 exists because "comparable" cannot safely be interpreted after seeing code.
K4 is therefore replaced by the following, all fixed now.

### 2.1 Counting rule

The AST rule is **imported unchanged** from `scripts/djinn_adapter_cost_measure.py`
— the same rule G4 used. It is not re-derived and not tuned after counts are seen.

### 2.2 Counted and not counted

**Counted (contract-facing, workload-specific):** code the application author
writes *because* the workflow runs through that arm's remote boundary — state
handle management, identity and version plumbing, program submission and
serialisation glue, ownership and cleanup calls, retry identity, result
reconstruction, and error translation.

**Not counted:** the tensor-program body itself. Both arms run the same
mathematical edit; in Djinn it appears as ordinary inline PyTorch, in Ray inside a
submitted callable. Counting that body would double-count identical work and
manufacture a difference. What is counted is the **wrapping**, which is precisely
where the arms differ.

Also not counted: imports, blank lines, comments, and anything in shared
infrastructure both arms use unchanged.

### 2.3 Serialized program definitions

A serialized program the Ray arm ships **does** count as workload-specific code
to the extent the author writes it — the `def` wrapper, the closure capture, the
argument marshalling. The tensor operations inside it do not, by §2.2.

### 2.4 Shared infrastructure

Model loading, tokenisation, image encode/decode, seeds, and the correctness
oracle are shared and counted in neither arm. Any component used by only one arm
is counted in that arm.

### 2.5 Numerical decision rule, fixed now

Let `C_D` and `C_R` be contract-facing workload-specific SLOC for Djinn and the
programmable Ray arm, summed over the recorded edit programs.

- **K4 fires (diffusion demoted)** when `C_R <= 1.25 * C_D`. This is G4's frozen
  defeat condition, reused unchanged rather than re-invented.
- **K4 does not fire** when `C_D <= 0.5 * C_R` — Djinn needs at most half.
- **Between those** — `0.5 * C_R < C_D < C_R / 1.25` — the code axis is
  **inconclusive**, and the decision falls to the guarantee matrix (§2.6) plus the
  structural advantages in §3. It is not resolved by picking whichever direction
  the numbers lean.

Spans for **both** arms are frozen and sealed **before either arm's numbers are
read**, as G4 froze Arm D before Arm R existed. Per-arm declarations are reported
both included and excluded.

### 2.6 Guarantee matrix, required before counting

Both arms are scored on: named state identity · ownership enforcement · version or
generation fencing · idempotent retry · expiry · explicit cleanup · cleanup on
abrupt client death · failure propagation to the client · alias topology
preservation · mutation visibility · exception type and diagnostic fidelity ·
concurrent-session isolation.

Every row where the arms differ is recorded **in both directions**. An advantage
that exists only because one arm omits a guarantee the other provides is not an
advantage (kill criterion #11).

### 2.7 Indeterminacy

The K4 comparison is **indeterminate**, and no verdict is reported, when any of:

- a load-bearing guarantee row is unequal or unverified;
- either arm's counted spans were altered after its numbers were read;
- the Ray arm was denied a mechanism Djinn's trust model permits;
- fewer than three independently recorded edit programs were expressed by both arms.

Indeterminate is a real outcome, as it was in G4. It is not resolved by choosing
the more favourable reading.

## 3. Structural advantages that could carry the screen

Unchanged from v1 §3 except that the final item is replaced per §0.1. At least one
must be demonstrated, not argued:

- large evolving latent or activation state;
- expensive prefix or trajectory recomputation;
- independent adaptive requests;
- significant avoided transfer;
- meaningful session concurrency;
- **semantic behaviour the programmable actor cannot preserve** — alias topology,
  in-place mutation visibility, exception type and diagnostic, or tensor identity
  across edits — at comparable cost.

## 4. Kill criteria

K1, K2, K3, K5, K6, K7 are carried forward from v1 §2 unchanged. K4 is replaced by
§2 above.

## 5. Order of work, fixed

1. Characterise the native workflow only — no Djinn, no Ray. Record what persists
   between edits, sizes and alias topology, creation cost, what is immutable and
   shareable, which operations vary, whether they are parameterisable, whether
   they are expressible as a generic program, which genuinely need LazyTensor
   behaviour, how often the user must observe a result before constructing the
   next edit, what existing tools transfer or recompute, and whether a credible
   idle interval exists. **Preserve representative edit programs and rejection
   cases.**
2. Run the analytical opportunity gate (§6). Stop if it fails.
3. Audit specialized incumbents against source and executable behaviour, not
   documentation claims — including graph-based servers, which may be a stronger
   incumbent than a conventional inference API. Check for stateful latent reuse,
   server-side latent references, interactive graph modification, partial
   denoising restart, cached intermediate features, generic workflow graphs, and
   GPU-free remote clients.
4. Build the programmable Ray arm; freeze its interface and accounting.
5. Test whether it expresses the independently recorded edit programs; count
   under §2; score the guarantee matrix; run plants. **Decide K4 and K5 here.**
6. Only then implement or tune the Djinn arm.

Djinn is implemented **last**, so the screen cannot be shaped around it.

## 6. Analytical opportunity gate

Before any performance experiment, estimate and record: persistent private-state
bytes; model and immutable-state bytes; recompute FLOPs and measured native time;
minimum unavoidable transfer; expected transfer time; the number of concurrent
sessions required for state to matter; and a **static upper bound on possible
Djinn improvement**.

Stop if state is negligible, recomputation is cheap, or the upper bound cannot
affect a user-visible endpoint.

## 7. If diffusion also fails

Unchanged from v1 §5. Stop searching for workloads and return to a direct
evaluation of the transparent-PyTorch GPU-disaggregation thesis.

## 8. Out of scope during this screen

`__torch_dispatch__` capture redesign; broad operator certification; Dynamo
integration; SRG reconstruction; multi-GPU scheduling; dispatcher work unrelated
to the selected paths; paper-performance prose.
