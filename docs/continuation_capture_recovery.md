# Recovering a lost capture response

`ContinuationCaptureClient` is an opt-in client for synchronous model-v1
continuation captures. It negotiates `djinn.capture-attempt/1`, binds to one
worker incarnation and one session epoch, and keeps the exact serialized
request until its outcome is known. An identical retry within the retained
response window returns the original result and handle without running a
second capture. A changed request under the same attempt identity is refused.

```python
import asyncio
import torch
from djinn import ContinuationCaptureClient

# coordinator is an initialized DjinnCoordinator; the model is registered.
client = await ContinuationCaptureClient.connect(coordinator, "notebook-a", 1)
try:
    result, metrics = await client.capture(
        "registered-model-fingerprint",
        {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)},
        cut=5,
        role="donor",
        handle_only=True,
    )
except (ConnectionError, OSError, EOFError, asyncio.IncompleteReadError):
    # Retry the original serialized bytes, not a newly constructed operation.
    result, metrics = await client.retry()
assert result is None
donor_handle = metrics["continuation"]["handle"]
```

The same client can capture a recipient with `role="recipient"` and
`handle_only=False`; its normal result tensor is retained for replay as well.
Capture attempt versions count successful protected captures, independently
of semantic-KV model-step versions. Only one capture attempt may be
outstanding per session through this client. Existing non-replayable generic
captures remain available, and resume operations use their existing protocol.

An expired response returns `CAPTURE_ATTEMPT_RESULT_EXPIRED` without running
the capture again. Its `capture_attempt.effect` reports whether the capture
committed. If a committed response is unavailable, the handle may be unknown
to the client and its checkpoint remains session-owned until session cleanup.
The application must explicitly call `acknowledge_unavailable()` to accept
that outcome before starting another protected capture. Closing the session
releases its captures; retrying after close refuses instead of returning a
dead handle. A close concurrent with an in-flight reply can invalidate a
handle that was returned before the close linearized.

This is a bounded same-live-worker protocol, not recovery across worker
restart or exactly-once external tool execution. A changed worker incarnation
is reported as `CAPTURE_ATTEMPT_WORKER_CHANGED`; the previous outcome is
unknown. The capability is advertised under
`deployment_profile.continuation.capture_attempt`. Session IDs are at most
256 UTF-8 bytes and attempt counters are bounded non-negative 63-bit integers.
Replay metadata and any returned tensor backing are budgeted and expire using
the worker's configured response-retention interval.
