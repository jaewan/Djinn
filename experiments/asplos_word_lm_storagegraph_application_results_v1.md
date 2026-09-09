# Word-LM StorageGraph application results v1

Protocol: `asplos_word_lm_storagegraph_application_protocol_v1.md`.
Implementation: `9f82a36`. Artifact:
`artifacts/asplos/word_lm_storagegraph_v1_20260820_9f82a36`.

Verdict: `REFUSED_COVERAGE`. No performance result was produced.

The functional two-layer word-LM forward, autograd gradient and clipped update
captures on CPU. On the required A40/cuDNN path, PyTorch 2.8's LSTM invocation
passes its flat-weight `torch.storage.UntypedStorage` to `_VF.lstm`; `make_fx`
cannot represent that argument and refuses registration with
`NotImplementedError`. This occurred at the first frozen seed before either
publication arm existed or any timing was read.

Disabling cuDNN makes a different fallback graph captureable, but would change
the deployed application and its performance, so it is not used to rescue the
gate. The result identifies a real integration requirement: Djinn needs a
compiler seam that can retain opaque backend-owned storage/artifact identity
while deriving effects around the call. The current make_fx-only registered
graph cannot yet serve as the universal PyTorch lifecycle boundary.

This refusal does not negate the P2 storage mechanism. It means item 3—real
application benefit—remains unmet, and no ASPLOS application-performance claim
may be made from the current StorageGraph path.
