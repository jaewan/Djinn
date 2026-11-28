# Donor capture without logits

A notebook-style intervention may need a donor's activation at a known block
without needing its final prediction. For that case, the existing model
execution request accepts `output: "handle_only"` on a donor capture. The
worker runs the supported model through the requested inclusive block, retains
the donor's final-token activation, and returns no result tensor. The opaque
handle is returned in `metrics.continuation.handle`.

For example, the continuation metadata in an `EXECUTE_MODEL` request can be:

```json
{
  "schema": "recipient-continuation/1",
  "op": "capture",
  "role": "donor",
  "cut": 5,
  "output": "handle_only"
}
```

Send one nonempty `torch.long` `input_ids` tensor of shape `[1, sequence_length]` in the
same request, with the session ID, epoch, registered model fingerprint and
generic execution phase required by model-v1. To use the donor, capture a
recipient at the same cut in the same live session and resume it with the
recipient handle, donor handle and `donor_all_channels` or
`donor_first_half_channels` update. Close the session when finished. Handles
are session-owned; they cannot be consumed by another session.

The supported recipes are the stock, resident, single-device GPT-2, OPT and
Llama causal LMs under Transformers 4.44.2 in eager evaluation mode, with no
KV cache, mask, explicit positions, model parallelism or ring streaming.
Llama rotary scaling is not supported. Other models and unsupported inputs
are refused. Model wrapper and global forward hooks are also refused. Hooks
and other side effects outside the requested prefix are not executed as part
of this operation. The named model-v1 profile lists the qualified recipes
under `deployment_profile.continuation.donor_prefix_recipes`.

The qualified model's normal eager forward runs until a private capture hook
at the selected block stops it. The worker then joins the producer and
publishes the session-owned handle. This is a completed donor capture, not a
suspended Python frame or a general continuation of arbitrary model code.

Omitting `output` preserves the existing donor capture and its full-logit
result. For rollback or a matched full-compute comparison, start the worker
with `DJINN_DONOR_PREFIX_ENABLED=0`; handle-only requests then execute the
full forward and still return no donor result tensor. Set this before worker
startup: named-profile configuration is frozen during its lifetime.
