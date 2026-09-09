# NNsight/NDIF substitution — environment, characterization, and pre-comparison findings

Protocol: `experiments/asplos_nnsight_substitution_protocol_v1.md`,
SHA-256 `c4c7dcc81a5b3439f487adb087d5b53807bc7f1b1b6b9be33d9f589a6a3ca2f6`,
frozen before any Djinn adaptation was written.

Status: `evidence_only`. **No comparative outcome has been computed.** This
records the isolated environment, the refreshed characterization, the shared
oracle check, and two primary-source determinations that bear on H-NN1.

## 1. Isolated environment

`../.venv-a40-nnsight-20260818` — Python 3.11, **nnsight 0.7.0**,
`torch 2.8.0+cu128` (matched to the Djinn arm so same-A40 latency is
comparable), transformers 5.15.0. No sealed Djinn environment was mutated; their
`pip-freeze` is provenance for sealed artifacts.

### The transformers version gap is measured, not assumed away

The incumbent arm resolves transformers 5.15.0 while the Djinn arm is pinned at
4.44.2. Rather than assert this is immaterial, it was checked: `distilgpt2` at
revision `2290a626…` on the same prompt produces **bit-identical last-token
logits** under both versions —

```
' London' -61.366833   ' New' -62.157990   ' Chicago' -62.552773
' Paris'  -62.771198   ' Berlin' -62.940510
```

— matching `artifacts/asplos/native_activation_intervention_20260818` to six
decimals. Module naming is also identical (`transformer.h.3`). Recorded as a
protocol deviation that is **neutralised by measurement**.

## 2. Shared oracle holds across arms

nnsight reproduces the native reference exactly. Capturing `transformer.h.3` on
the clean prompt and patching the final position of the corrupted prompt yields
top-5 `[' San', ' T', ' Barcelona', ' Col', ' St']` — identical to the native
reference. The two arms are therefore comparable on the frozen oracle.

## 3. Task expressiveness, local mode (correctness only)

| task | nnsight local | note |
|---|---|---|
| T1 capture + selective return | **works** | `.save()` inside `trace()` |
| T2 patch within one trace | **works** | in-place assignment on `.output` |
| T3 reuse across two traces in one session | **works** | `model.session()` |
| T4 reuse across independent invocations | **works locally, and this proves nothing** | see §5 |
| T5 user arithmetic and reductions | **works** | |
| T6 locally defined helper executed remotely | **works** | 0.6 serialize-by-value |

**T4's local pass is not evidence.** In local mode there is no boundary: the
saved tensor simply remains on `cuda:0` in the same process. H-NN1 is about
*remote* execution and can only be tested against a server.

Two incidental programming-model observations, recorded because they are
properties of the incumbent rather than opinions:

- nnsight's tracer calls `inspect.getsourcelines` on the calling frame, so a
  trace cannot be driven from stdin or an `exec`'d string — the intervention must
  live in a real source file.
- The documented `...output[0]` idiom means *tuple index* under transformers 4.x
  and *batch index* under 5.x, and silently returns a differently-shaped tensor.

## 4. Refreshed characterization (current primary sources)

- **0.6 (2026-02-26)** serializes functions and classes **by value**: local
  packages are shipped and rebuilt server-side, so user-defined helper code runs
  remotely. Fixed setup cost fell ~1,100 µs → ~210 µs, 2.4–3.9× end-to-end.
  **Consequence: Djinn may not claim programmability as a differentiator.**
- `session()` bundles multiple traces into **one request**; a value saved in one
  trace may feed another **within that session**.
- `.save()` is required for any value to survive a trace.

## 5. Primary-source determination on cross-request persistence

H-NN1 turns on whether user values persist worker-side across *independent*
requests. Determined from the pinned 0.7.0 source, not from documentation:

- `RequestModel.deserialize(request, persistent_objects, compress)` accepts a
  `persistent_objects` table, which at first reading looks like server-side value
  retention and would defeat H-NN1.
- It is not. `modeling/vllm/serve/server.py:54` binds
  `_persistent_objects = model._remoteable_persistent_objects()` **once at server
  startup**, from the model. `modeling/vllm/vllm.py:504` shows its contents: the
  model and its tokenizer. It is a pickle persistent-ID table that lets a
  client's serialized intervention graph *reference the server-resident model*
  without shipping weights. It does not accumulate user values and is not
  per-session.
- `ndif-session_id` (`intervention/backends/remote.py:897`) is a WebSocket
  correlation header linking a streaming status channel to a request, not value
  retention.

**Finding:** in nnsight/NDIF, the *model* is persistent server-side; *user-saved
activations are returned to the client* and must be re-uploaded to be reused by a
later independent request. H-NN1's premise survives its first primary-source
test. This is a determination about the protocol, not yet a measurement of
traffic or latency.

## 6. A finding that cuts the other way

`intervention/backends/local_serve.py` documents its client as: *"The client does
NOT need a GPU or dispatched model. Only the meta model is needed for envoy
proxies."*

The incumbent therefore also offers a **GPU-free client** against a remote
model-resident server, using the same `RequestModel` serialization as the NDIF
remote backend. Djinn's sealed C1a/C1b GPU-free-client results remain true, but
they are **not** a differentiator against this incumbent, and the paper may not
present a GPU-free client as one without a matched comparison. This is consistent
with `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`
§4.5, which already required matched locked clients for Djinn, NNsight, Ray and
an HTTP/gRPC client before attributing footprint to the Djinn abstraction.

## 7. Blocked: how to obtain a matched remote deployment

The protocol requires self-hosting on the same A40; public NDIF is unmatched
hardware and its latency may not be read as an abstraction comparison. Two paths,
both needing a decision:

1. **Full NDIF stack.** `ndif-team/ndif` needs Docker and Docker Compose. Both
   binaries are present (27.3.1 / v2.29.7) but **the daemon is not reachable from
   this account**. Enabling it is a host-level action requiring user authority.
2. **`nnsight-vllm-serve` via `LocalServeBackend`.** No Docker needed, same wire
   format as the NDIF remote backend, and a GPU-free client. It requires
   installing **vLLM** into the isolated nnsight environment. The complication is
   scientific rather than logistical: serving the model under vLLM changes its
   numerics relative to HF transformers, which conflicts with the frozen
   condition that both arms share an identical numerical oracle.

Path 2 is preferred if the oracle can be re-anchored — for example by making the
oracle a *within-arm* clean-versus-patched differential rather than a
cross-arm bitwise comparison — but that is a change to a frozen condition and is
not made unilaterally.

Until one path is chosen, T4, T7, T8, traffic, and latency remain unmeasured, and
no verdict on H-NN1 may be reported.

## 8. Self-hosted NDIF is running — the non-Docker path works

The Docker escalation was **not needed**. `ndif`'s documented bare-metal path
brought up a full self-hosted deployment on this A40 with no host privileges.

### Pinned identities

| component | identity |
|---|---|
| NDIF source | `github.com/ndif-team/ndif` @ `b8950c97358acaa0c9c97b2350b80ce5f97dde63` (2026-05-26), `pip install -e` |
| NDIF env | `../.venv-a40-ndif-src-20260818`, Python 3.13.12 |
| client env | `../.venv-a40-nnsight-py313-20260818`, Python 3.13.12, nnsight 0.7.0 |
| torch (all arms) | `2.8.0+cu128` |
| model | `distilgpt2` @ `2290a62682d06624634c1f46a6ad5be0f47f38aa` |

### Route taken, and the three defects found on the way

1. **PyPI `ndif==0.0.1` is not the documented quick start.** It has no `doctor`
   and no `env`, and its `ndif start` *requires* externally-provided Redis and
   MinIO rather than launching them. The repository source at `b8950c97` has all
   three. Recorded because "`pip install ndif`" does not currently get you the
   documented experience.
2. **NDIF's dependency set pulls CUDA-13 torch (2.13.0) that this driver cannot
   use.** Driver 560.35.03 exposes CUDA 12.6, so the controller actor failed with
   *"The NVIDIA driver on your system is too old (found version 12060)"*. Fixed
   user-locally by installing `torch==2.8.0+cu128`, which also **improves**
   protocol matching: all three arms now share one torch build.
3. **Ray Client (`ray://localhost:10001`) cannot start a specific-server** under
   ray 2.50.0 + Python 3.13; its log files are created empty. The Ray *cluster*
   is healthy — a direct connection to `:6385` reports 1 node, `GPU 1.0`,
   `CPU 72.0`. Worked around with `ndif deploy --ray-address 169.229.54.14:6385`.
   This is a Ray defect, not permissions, ports, GPU, or NDIF.

`ndif doctor` reports **all checks passed** after two user-local fixes
(`mkdir -p ~/.ndif`; put the venv's `ray` on `PATH`).

### The client/server Python coupling is a real deployment constraint

The first remote attempt reached the server and was refused:

> `ConnectionError: Client python version 3.11 is incompatible with the server.
> The minimum supported version is 3.13.`

This follows from serialize-by-value: shipping source, functions and classes
couples the client's interpreter to the server's. It is a genuine
deployment/setup difference to record under measurement 4, and it is why a second
client environment on Python 3.13 was required. Djinn's client and worker are
both 3.11 and are not coupled this way — but that is a difference to *measure*,
not yet a claim.

### Remote smoke test: it works, and it shows the egress

Two remote jobs completed against the self-hosted deployment: capture (10.6 s
including first-request model provisioning) and patch (0.2 s).

**The activation came back to the client.** `captured_device` is `"cpu"` after
the trace, and the client's progress display shows two payload downloads of
**485 KB** and **474 KB**. This is the first *observed* evidence — as opposed to
the source reading in §5 — that a saved activation egresses to the client rather
than staying worker-resident. It is consistent with H-NN1's premise. It is not
yet a traffic measurement under the protocol.

### A finding that bears on the frozen oracle

The cross-arm top-5 comparison did **not** match exactly:

| | position 1–2 | positions 3–5 |
|---|---|---|
| native reference | ` London`, ` New` | ` Chicago`, ` Paris`, ` Berlin` |
| NDIF remote | ` London`, ` New` | ` Paris`, ` Chicago`, ` St` |
| native patched | ` San`, ` T` | ` Barcelona`, ` Col`, ` St` |
| NDIF patched | ` San`, ` T` | ` St`, ` Barcelona`, ` Col` |

Top-2 agree exactly in both cases; the tail reorders. The native reference's own
logits show why this is expected rather than alarming: ` Chicago` −62.5528,
` Paris` −62.7712, ` Berlin` −62.9405 are near-ties, and any kernel, dtype, or
device difference reorders them.

**Consequence:** the frozen protocol's condition of an identical cross-arm
numerical oracle is too brittle to survive a legitimate engine difference, even
between two HF-transformers deployments. The tolerance-based form the user
already specified for a hypothetical protocol v2 — same prompts, layers,
positions, intervention, top-k *relationship*, and effect direction/magnitude
tolerance — is needed for **v1 as well**. This is reported, **not applied**: the
protocol is frozen and is not amended unilaterally.

### Status

The preferred path is open: full self-hosted NDIF on the same A40, so T4, T7, T8,
traffic accounting, and matched latency are all reachable under protocol v1 once
the oracle question is settled. Protocol v1 is **not** closed as
`BLOCKED_INFRASTRUCTURE`.

## 9. Protocol v1 closure and the bounded numerical root-cause audit

### v1 disposition

```text
v1 development smoke:
  exact cross-arm top-5 condition not met
  no confirmatory verdict produced
  observed output excluded from v2 threshold selection
```

This is **not** a Djinn correctness failure and **not** an NNsight correctness
failure. It shows that v1's cross-engine *equality* oracle is inappropriate for
the arms being compared. Protocol v1 is preserved unmodified; it is superseded by
v2 rather than amended.

### Audit: is exact matching recoverable?

Checked before weakening anything, per direction.

| item | native reference arm | NDIF arm | equal? |
|---|---|---|---|
| repo / revision | `distilgpt2` @ `2290a626…` | same | ✓ |
| tokenizer, exact input IDs | `[464, 47316, …]` | identical, both prompts | ✓ |
| weight dtype | float32 | **bfloat16** | ✗ |
| activation dtype | float32 | **bfloat16** | ✗ |
| logits dtype | float32 | **bfloat16** | ✗ |
| default dtype | float32 | **bfloat16**, set unconditionally | ✗ |
| autocast | none | **bf16 autocast** around every execution | ✗ |
| TF32 matmul | off (deterministic algorithms + `CUBLAS_WORKSPACE_CONFIG`) | **`allow_tf32 = True`** | ✗ |
| attention backend | eager | eager (see below) | ✓ |
| `eval()` | yes | yes (`dispatch=True`, inference actor) | ✓ |
| transformers | 4.44.2 / 5.15.0 (verified bit-identical) | 5.15.0 | ✓ |

Source of the three divergences, all in
`ndif-src/src/ndif/services/ray/deployments/modeling/base.py` at `b8950c97`:

- line 646 — `dtype: str | torch.dtype = torch.bfloat16` is the actor default;
- line 106 — `torch.set_default_dtype(torch.bfloat16)`, **unconditional**;
- line 107 — `torch.backends.cuda.matmul.allow_tf32 = True`, **unconditional**;
- line 441 — `autocast(device_type="cuda", dtype=torch.get_default_dtype())`
  wraps execution, so it runs in bf16 **regardless of the weight dtype argument**.

`DeploymentConfig` exposes no `dtype`. The only override is a custom
`actor_class`, and because lines 106/107/441 are unconditional, an fp32 subclass
would still execute under bf16 autocast with TF32 unless it also replaced
`__init__` and `execute` — at which point the measurement would be of a *modified*
NNsight, not NNsight.

### The audit reproduced the capture exactly, which localises the cause

Running the native model under NDIF's serving configuration — bf16 weights, bf16
autocast, TF32 on, eager attention — reproduces NDIF's captured activation
**bit-for-bit**: `act_last_sum = 36.0225` on both arms. Under `sdpa` it is
34.9795, which is how the attention backend was confirmed as eager. So the
capture path is fully explained by dtype/autocast/attention and contains no
unexplained residue.

### Why exact top-k ordering is not recoverable, independently of any observation

The residual ranking difference is not a numerical *error*; it is that the
quantity is undefined. NDIF's returned bf16 logits contain exact ties inside the
top-5:

| clean logits | value | | patched logits | value |
|---|---:|---|---|---:|
| ` London` | −61.250000 | | ` San` | −57.750000 |
| ` New` | −62.000000 | | ` T` | −58.000000 |
| ` Chicago` | **−62.500000** | | ` Barcelona` | **−58.250000** |
| ` Paris` | **−62.500000** | | ` St` | **−58.250000** |
| ` St` | **−62.750000** | | ` Col` | **−58.250000** |
| ` Amsterdam` | **−62.750000** | | ` Rio` | −58.500000 |
| ` Berlin` | **−62.750000** | | | |
| ` E` | **−62.750000** | | | |

Only **4 distinct values among the top 5** for clean, and **3 among the top 5**
for patched. `Chicago` and `Paris` are numerically equal; four tokens tie at
−62.750000 while only one of them can occupy position 5. Which one appears is
`topk`'s tie-breaking, not model behaviour. bf16's spacing near −62 is 0.25, and
the fp32 reference's own gaps there are 0.22 and 0.17 — smaller than one bf16
step.

**Therefore exact cross-arm top-k ordering equality is an invalid oracle for a
bf16-serving arm, as a matter of representable precision rather than as a matter
of the discrepancy that was observed.** That is the independent justification v2
requires, and it is why v2's thresholds are not fitted to §8's numbers.

### Deployment observations, recorded as observations only

The PyPI-versus-source discrepancy, the CUDA-13 torch override, the Ray Client
failure, and the client/server Python coupling are recorded in §8 as deployment
facts. **None of them is a comparative claim**, and none may be cited as one until
measured under a frozen protocol.
