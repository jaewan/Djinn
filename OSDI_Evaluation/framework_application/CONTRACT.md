# Framework application gate, 2026-09-21

This is the revised-plan application contract, three arrangements and ownership
review. Freeze before measured acquisitions. It is a bounded framework probe
using real pretrained activations, not the complete head-patching application.

## Task and explicit scope decision

The full proposed episode captures GPT-2 clean/corrupt values, evaluates head
interventions, returns scores, accepts a client-selected composite intervention,
then closes. Current generic RemoteTensor cannot execute its transformer:
integer token tensors, embedding, attention, normalization and model hooks are
outside the supported contract. Capture an actual native operator census to
document this boundary; operator spelling differences alone are not proof that
equivalent decompositions are impossible.

The runnable slice is explicitly narrower: **activation projection analysis**.
Use case0 from the frozen head-patching development protocol and layer9, fixed
before observing results. Capture real final-token clean/corrupt concatenated
head values and attention output-projection weight with native GPT-2 FP32.
Capture occurs once outside all measured arrangements and is charged separately
in provenance; no arm is credited with remotely executing the transformer.

For each head h, compute the squared norm of its contribution to the projected
clean-minus-corrupt difference: ||delta_h W_h||^2. Return 12 scores. Independent
client Python sorts these scores (ties by increasing head index); client0 chooses
the largest and client1 the second largest. The client then requests an edited
private copy of the corrupt vector, replacing the selected head with the clean
value, and obtains its projected vector. This is a data-dependent second request,
but the score is not an effect on final model logits and is not a discovered
causal circuit. A complete causal interpretation still requires model execution.

Inputs: FP32 donor/recipient [1,768], weight [768,768], head mask [12,768]. Outputs:
12 FP32 scores and one [1,768] FP32 projection. Independent per-head FP64 native
arithmetic checks the fixture at rtol1e-4/atol1e-5; all arms compare full returned
tensors at that predeclared tolerance and separately report bit equality.

## Three code sketches

The shared `program.py` contains only ordinary tensor arithmetic, views and
mutation. It contains no RPC, lease, ownership, placement or model callback.

Native local:
```
donor, recipient, mask, weight = fixture_to_cuda()
scores, temporaries = diagnose(torch, donor, recipient, mask, weight)
head = choose(scores.cpu(), client_rank)
output, temporaries = apply_selected(torch, donor, recipient, weight, head)
observe(output.cpu())
```

Capable centralized service:
```
# client: scientific decision remains here
owner = service.open()
scores = service.diagnose(owner)
head = choose(scores, client_rank)
observe(service.apply_selected(owner, head))
service.close(owner)
# worker: application-specific endpoints call the same program functions,
# own one shared weight/mask plus private per-owner values, and release state.
```

Djinn independent GPU-free client:
```
session = RemoteTensorSession(address)
weight, mask = publish_or_attach_immutable(session, fixture)
donor, recipient = upload_private_inputs(session, fixture)
with session.group():
    scores, temps = diagnose(torch, donor, recipient, mask, weight)
head = choose(scores.materialize(), client_rank)
with session.group():
    output, temps2 = apply_selected(torch, donor, recipient, weight, head)
observe(output.materialize())
session.release(scores, output, *temps, *temps2)
session.close()
```

Explicit initialization, upload/attach, grouping, materialization and temporary
release remain integration work. Scientific arithmetic and decision logic need
no application-specific Djinn worker handler. This is bounded explicit framework
execution, not transparent arbitrary eager PyTorch or automatic region capture.

## Supported ownership and failure contract

| Event | Semantic authority / observable behavior | Storage obligation |
|---|---|---|
| Shared attach | Capability-authorized immutable backing; same backing identity across clients | Retain while any owner/physical hold remains |
| Client closes | Refuse future use by that owner; another owner survives | Reclaim only uniquely unowned completed backing |
| Client chooses head | Decision occurs after returned scores, in independent CPU process | Inputs remain live across request boundary |
| Private head mutation | Working-copy views share backing; original recipient and donor unchanged | Hold execution inputs until GPU completion |
| Base variable/handle released | A retained alias still denotes the value | Do not free backing with a surviving alias |
| Parked alias referenced | Same logical value and view geometry after restoration | Restore required backing before use |
| Group execution fails | Current explicit group is transactional, not eager prefix-commit | Discard unpublished staging; preserve prior authoritative state |
| Restore cancelled | No claim that cancellation undoes issued copies | Completion/placement authority outlives requester |
| Response lost after execution | Mutation outcome can be ambiguous; do not replay or blindly continue | Existing request/lease custody governs cleanup |

The first five normal-path properties plus alias parking/restore are acquisition
targets. Cancellation, ambiguous responses and group rollback require existing
route regressions or new fault tests; do not infer them from a successful
application run. Inventory those tests separately. Placement eligibility does not
require parking: retain under available capacity, park only as a lifecycle
correctness probe here. No capacity advantage is claimed.

Do not use allocating atomic phases for this slice. The known terminal-parking
reservation gap must be repaired before that path is selected. Ordinary bounded
groups followed by explicit quiescent park/restore use an existing different
contract; they do not claim atomic execute-and-park semantics.

## Measurement and decision gates

Two distinct CUDA-hidden client processes share one worker. Require shared
backing identity, private-output correctness, client-side decisions, owner-close
survival, alias validity and bounded handle/backing counts across repeated
episodes. Measure startup/capture/onboarding separately from warm episode
diagnose -> client decision -> edited projection response and explicit cleanup.
No sleeps or inflated state to manufacture pressure.

Compare native local (lower bound), capable centralized service, and Djinn
explicit groups. Report transport/setup differences; do not claim cross-host
efficiency from loopback or comparable onboarding when one service preloads
fixture state. Record complete RPC bytes when available, counts, retained bytes,
cleanup, and exact source. Latency results must not silently exclude failed
episodes. Queueing under concurrent clients is included in observed responses;
do not infer worker service time from client latency.

Before seeing timings, choose two provisional engineering targets for this
small interactive arithmetic slice: warm episode median <=100 ms, and added
median cost over the centralized implementation <=20 ms. These are research
design budgets, not externally validated industry SLOs. Report actual values
even if either target fails; do not tune targets after observation.

Go to a second *different* lifecycle slice only if semantic gates pass and the
remaining integration consists of generic client declarations rather than a
new application-specific ownership service. If cost gates fail, identify the
boundary cost before broadening coverage. A positive result qualifies this
arithmetic slice only. The full transformer episode remains a separate no-go
with the current generic profile, regardless of this result.
