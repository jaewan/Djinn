# Prospective LazyTensor causal-advantage protocol v1.3 — frozen program set

Status: **FROZEN** 2026-08-19, before either arm was implemented against these
programs and before any count was read.

Supersedes `experiments/asplos_lazytensor_causal_advantage_protocol_v1_2.md`
(SHA-256 `983bca26178c8f5b67a8ed3360a13e885b99e78f25c050ee74dedb96279879ec`),
preserved unmodified. **v1.2 produced no result**: its identity repairs and plants
were implemented and dry-run, and no count of any kind was executed under it.

Chain: v1 `ded289bf8dc35be0…` → v1.1 `23960b5cc718fac1…` → v1.2 `983bca26178c8f5b…` → v1.3.

## 1. Program selection was assigned externally

v1.2 §8 required at least three programs, forbade selecting any because Djinn
supports it, and required one stressing views and in-place mutation. It could not
remove the deeper problem: **I would have been choosing the programs I am also
measuring.** The selection below was therefore assigned externally, and I did not
choose its members, sources or rationale.

## 2. The conflict in the assignment, and its resolution

The assignment named exact legacy programs *and* a contemporary tutorials
revision. Those constraints are incompatible, established by exhaustive search
rather than assumed:

- At `4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531` (2026-07-31, current main) the
  repository contains **no `clamp(min=0)` anywhere**, and **no `input_linear`,
  `middle_linear` or `output_linear` anywhere**.
- Both were removed by a single commit,
  `ce58d5904c04c4be10561447e41a153f573a3f93` (2020-12-03), *"Replace 'Learning
  PyTorch with Examples' with fitting sine function with a third order
  polynomial (#1265)"*.
- The parent of that commit,
  `133e5b6a84e126cbcfbc5c11eeb6286185dbec2f` (2020-12-03), contains the specified
  programs verbatim.

**Resolution, assigned externally:** the exact predeclared programs and their
semantic rationale take precedence over the revision preference.

**Required description, to be used verbatim wherever these programs are
described:**

> Programs prospectively selected from the official PyTorch tutorials repository
> at its 2020-12-03 revision immediately preceding the tutorial rewrite; all
> selected operations remain supported under the pinned PyTorch 2.8 runtime.

They may **not** be described as coming from the contemporary tutorial.

## 3. Pinned sources and complete hashes

| revision | date | file | sha256 |
|---|---|---|---|
| `133e5b6a84e126cbcfbc5c11eeb6286185dbec2f` | 2020-12-03 | `beginner_source/examples_tensor/two_layer_net_tensor.py` | `a47494ba1719b8d8060bf5c1f645a39ab5ec75d6ecd1d6c6f5d5d120c6bdd430` |
| `133e5b6a84e126cbcfbc5c11eeb6286185dbec2f` | 2020-12-03 | `beginner_source/examples_nn/dynamic_net.py` | `942bf5f3faad34d736ccac16b01aadfbef5c57438f1589c9095845b40f71a355` |
| `4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531` | 2026-07-31 | `beginner_source/examples_tensor/polynomial_tensor.py` | `fa4f0b90460bce9587e315e380c1993f3572dc5afbbe968d9d98c20d6dcf6f82` |

Repository: `https://github.com/pytorch/tutorials`, clone at
`../pytorch-tutorials`, outside the Djinn repository.

P2's source is the pinned **PyTorch tensor-view semantics** of the runtime under
test (`torch 2.8.0+cu128`), not a tutorials file. Its oracle is native PyTorch
behaviour on that runtime.

## 4. The confirmatory set: P1–P5

| # | program | source | role |
|---|---|---|---|
| P1 | two-layer forward and loss | `133e5b6a` | matrix DAG |
| P2 | view and in-place mutation | pinned tensor-view semantics | alias and mutation |
| P3 | manual tensor training step | `133e5b6a` | stateful update |
| P4 | DynamicNet | `133e5b6a` | dynamic control flow, weight sharing |
| P5 | polynomial forward and loss | `4d66ab3f` | current-tutorial temporal control |

### Exact extracted regions

**P1** — `two_layer_net_tensor.py` lines 43–48:
`h = x.mm(w1)` · `h_relu = h.clamp(min=0)` · `y_pred = h_relu.mm(w2)` ·
`loss = (y_pred - y).pow(2).sum()`

**P2** — constructed from documented view semantics:
`view = base.transpose(0, 1)` · `subview = view.narrow(0, 1, k)` ·
`subview.add_(delta)`, returning `base, view, subview`.
Oracle: storage/alias partition; sizes, strides, storage offsets; mutation
visible through **all** aliases; `view` remains non-contiguous; values match
native PyTorch.

**P3** — `two_layer_net_tensor.py` lines 43–62, one iteration: the P1 forward plus
`grad_y_pred = 2.0 * (y_pred - y)` · `grad_w2 = h_relu.t().mm(grad_y_pred)` ·
`grad_h_relu = grad_y_pred.mm(w2.t())` · `grad_h = grad_h_relu.clone()` ·
`grad_h[h < 0] = 0` · `grad_w1 = x.t().mm(grad_h)` · `w1 -= learning_rate * grad_w1` ·
`w2 -= learning_rate * grad_w2`.
Transposed views, clone, boolean-index mutation and in-place updates are all
**load-bearing** and may not be replaced.

**P4** — `dynamic_net.py` lines 40–44:
`h_relu = self.input_linear(x).clamp(min=0)` · loop ·
`h_relu = self.middle_linear(h_relu).clamp(min=0)` · `y_pred = self.output_linear(h_relu)`.
The original loop is `range(random.randint(0, 3))`; the repetition count becomes an
explicit input, run at the prospectively fixed values **0 and 3** — the endpoints
of the original range, so no branch is selected for being supported.

**P5** — `polynomial_tensor.py`:
`y_pred = a + b * x + c * x ** 2 + d * x ** 3` · `loss = (y_pred - y).pow(2).sum()`

## 5. Permitted transformations, exhaustive

Reduce tensor dimensions while preserving rank and operator sequence · replace
random initialization with committed deterministic tensors · run one iteration
instead of many · parameterize device, dtype and seed · make P4's repetition count
explicit · extract the tensor region into a callable without changing its
operations.

## 6. Forbidden, exhaustive

Removing an operation because Djinn does not support it · replacing views with
copies · replacing in-place operations with functional ones · moving operations
between client and worker differently across arms · adding materialization
boundaries to make one arm work · selecting only dynamic branches that pass ·
rewriting P3 with autograd or a fixed actor method · excluding a program after
either arm has been attempted.

Both arms consume **byte-identical initial tensor values**, confirmed by input
digests before execution.

## 7. Decision treatment

- Verdicts are reported **per program and in aggregate**.
- A program Djinn cannot support is a **coverage/F4 result**, and stays in the
  denominator.
- A program the Ray arm cannot support **invalidates the baseline**, unless the
  unsupported behaviour exceeds Djinn's own trust or semantic scope.
- **A favourable aggregate may not conceal a failed program.**
- **P5 is a robustness control.** It cannot rescue a failure on P1–P4, and a P5
  pass may not be cited as evidence about the richer programs.
- If fewer than three programs execute with equal semantics, H-LT1 is
  **indeterminate or fails scope**. Programs are not replaced.

## 8. Scope of the whole study

P1–P5 are canonical program patterns, **not deployed applications**. Even a
successful H-LT1 leaves the paper needing a fixed real-application suite and a
remote-deployment evaluation. This study answers one question only: whether
LazyTensor has a causal programming and semantic advantage over a competent
programmable actor.

## 9. Order

v1.3 is committed **before** either arm is implemented against these programs and
before any count is read, per v1.2 §7.
