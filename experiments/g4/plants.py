"""Planted defects: proof that each guarantee's test can actually fail.

G4 v2 §4.2: a green row with no demonstrated rejection path is reported as
`unverified`, and §8.1 turns any unverified load-bearing row into an
indeterminate verdict. This file is how that demonstration is made.

Each plant switches **one** guarantee off, in whichever process owns it, and
declares which case names must then fail. The runner applies the plant, re-runs the
suite, and records whether the named cases actually failed. A plant whose cases
still pass means the test was vacuous.

Plants are applied by monkeypatch at import time in the target process, never by
editing a file. `experiments/g4/*` is harness and baseline code, so plants there
are fair game; **Djinn's frozen core is not patched here.** Arm D's rows whose
mechanism lives inside `djinn.core` / `djinn.server` are demonstrated instead by
naming the repository's own planted-defect and falsifier tests, listed in
`ARM_D_CITED_NON_VACUITY` and re-run by the runner. That is a weaker form of
evidence than a fresh plant only in that it was not written for this experiment; it
is a stronger form in that it is already sealed in the suite and cannot be tuned to
this experiment's needs.

`scope` is the process the patch must run in:
  driver -- the runner process (Arm R's client, Arm D's client)
  actor  -- the Ray actor process
  worker -- the Arm D subprocess
"""

from __future__ import annotations

# plant -> {"row", "arm", "must_fail": [case names], "scopes": {scope: fn}}
_REGISTRY: dict[str, dict] = {}


def _plant(name: str, *, rows: list[int], arm: str, must_fail: list[str]):
    """`rows` is a list because one guarantee can carry several matrix rows.

    Switching off the receipt table breaks rows 13, 14 and 15 at once; switching
    off CAS breaks 11 and 16. Declaring one row per plant and inventing extra
    plants to cover the rest would report more demonstrations than were made.
    """
    def register(scopes: dict):
        _REGISTRY[name] = {"rows": rows, "arm": arm, "must_fail": must_fail,
                           "scopes": scopes}
        return scopes
    return register


def catalogue() -> dict:
    return {k: {"rows": v["rows"], "arm": v["arm"], "must_fail": v["must_fail"],
                "scopes": sorted(v["scopes"])}
            for k, v in _REGISTRY.items()}


def apply(name: str, scope: str, target=None) -> None:
    """`target` is the *running* module for worker-scope plants.

    The Arm D worker runs as `__main__`, so `import arm_d_worker` inside a plant
    creates a SECOND module object and patching its `Worker` class changes nothing.
    Two plants silently did nothing for exactly this reason before the dry run
    caught them. Worker plants therefore receive the live module.
    """
    entry = _REGISTRY.get(name)
    if entry is None:
        raise SystemExit(f"unknown plant {name!r}; known: {sorted(_REGISTRY)}")
    fn = entry["scopes"].get(scope)
    if fn is None:
        return
    fn(target) if scope == "worker" else fn()


# --------------------------------------------------------------------------
# Arm R plants
# --------------------------------------------------------------------------


def _r_alias_clone():
    import ray_transactional as rt
    original = rt.encode_state

    def cloning(value):
        import torch

        def clone(v):
            if isinstance(v, torch.Tensor):
                return v.detach().clone()
            if isinstance(v, dict):
                return {k: clone(i) for k, i in v.items()}
            if isinstance(v, (list, tuple)):
                return [clone(i) for i in v]
            return v
        return original(clone(value))
    rt.encode_state = cloning


def _r_isolation_live():
    import ray_transactional as rt
    rt.published_state = lambda actor: actor.adapter.capture(actor.live)


def _r_decoder_unsafe():
    import io

    import torch

    import ray_transactional as rt

    def unsafe(blob, device):
        return torch.load(io.BytesIO(blob), map_location=device, weights_only=False)
    rt.decode_state = unsafe


def _r_no_digest_verify():
    import ray_transactional as rt
    rt.MetadataService.verify = lambda self, state_key, blob: None


def _r_no_bounds():
    import ray_transactional as rt
    rt.MAX_BLOB_BYTES = 1 << 62
    rt.MAX_TENSORS = 1 << 30
    rt.MAX_STORAGES = 1 << 30
    rt.MAX_DEPTH = 1 << 20
    rt.check_structure = lambda value: {"nodes": 0, "tensors": 0, "storages": 0}


def _r_no_session_check():
    import ray_transactional as rt
    original = rt.MetadataService.read

    def read(self, state_key):
        row = original(self, state_key)
        row.session = "*"
        row.continuation = "*"
        return row
    rt.MetadataService.read = read
    _patch_publish_session()


def _patch_publish_session():
    import ray_transactional as rt
    source = rt.MetadataService.publish

    def publish(self, **kwargs):
        kwargs["session"] = "*"
        kwargs["continuation"] = "*"
        return source(self, **kwargs)
    rt.MetadataService.publish = publish


def _r_identity_ignores_binds():
    import hashlib
    import json

    import ray_transactional as rt

    def weak(fn, *, dependencies, binds, generators_consumed=()):
        return hashlib.sha256(json.dumps({"qualname": fn.__qualname__}).encode()).hexdigest()
    rt.step_identity = weak


def _r_request_key_ignores_inputs():
    import hashlib
    import json

    import ray_transactional as rt

    def weak(*, session, continuation, op_id, step_digest, schema_version,
             state_keys, expected_versions, inputs, generators_consumed=()):
        return hashlib.sha256(json.dumps(
            {"session": session, "continuation": continuation, "op_id": op_id},
            sort_keys=True).encode()).hexdigest()
    rt.request_key = weak


def _r_no_producer_check():
    import ray_transactional as rt
    source = rt.MetadataService.publish

    def publish(self, **kwargs):
        kwargs["expected_producer"] = None
        return source(self, **kwargs)
    rt.MetadataService.publish = publish


def _r_no_cas():
    import ray_transactional as rt
    source = rt.MetadataService.publish

    def publish(self, **kwargs):
        live = {k: self.read(k).version for k in kwargs["expected_versions"]}
        kwargs["expected_versions"] = live
        return source(self, **kwargs)
    rt.MetadataService.publish = publish


def _r_no_receipts():
    import ray_transactional as rt
    rt.MetadataService.receipt = lambda self, request_key: None
    rt.MetadataService.check_op_id = lambda self, op_key, request_key: None


def _r_no_epoch_fence():
    import ray_transactional as rt
    original = rt.MetadataService.current_epoch
    rt.MetadataService.current_epoch = lambda self, worker: None
    source = rt.MetadataService.publish

    def publish(self, **kwargs):
        kwargs["epoch"] = None
        return source(self, **kwargs)
    rt.MetadataService.publish = publish
    del original


def _r_no_abort():
    """Row 18: publish anyway, then report the injected failure.

    Deliberately the same shape as `_d_no_crash_guard`, so the plant is symmetric
    between arms rather than testing two different mistakes.
    """
    import ray_transactional as rt
    source = rt.RayArm.execute

    def execute(self, **kwargs):
        if kwargs.get("fail_before_publish"):
            source(self, **{**kwargs, "fail_before_publish": False})
            raise rt.Refused("injected failure before publication")
        return source(self, **kwargs)
    rt.RayArm.execute = execute


def _r_rng_allowed():
    import ray_transactional as rt
    source = rt.step_identity

    def permissive(fn, *, dependencies, binds, generators_consumed=()):
        return source(fn, dependencies=dependencies, binds=binds,
                      generators_consumed=())
    rt.step_identity = permissive


# --------------------------------------------------------------------------
# Arm D plants -- harness-reachable rows only. Djinn's frozen core is not patched.
# --------------------------------------------------------------------------


# Module-level, deliberately: Djinn's registry REFUSES a closure, so a plant that
# wrapped the transition in a nested function was rejected at registration rather
# than planted. That refusal is Djinn's identity discipline working -- and it means
# the plant must be a module-level function reading a module global instead.
_D_STEP_WORD_LM = None
_D_STEP_EMFORMER = None


def _clone_tensors(result):
    return {**result, "tensors": {k: v.detach().clone()
                                  for k, v in result["tensors"].items()}}


def _cloning_word_lm_step(**kwargs):
    return _clone_tensors(_D_STEP_WORD_LM(**kwargs))


def _cloning_emformer_step(**kwargs):
    return _clone_tensors(_D_STEP_EMFORMER(**kwargs))


def _d_alias_clone(module):
    """Row 1: make the transition clone what it returns.

    Values stay identical and the LSTM's shared flat weight becomes eight private
    storages, so only the alias axis can catch it. This is the defect the F11
    adapter's comment warns about, planted on purpose.
    """
    global _D_STEP_WORD_LM, _D_STEP_EMFORMER
    import djinn_word_lm_rtt_gate as gate
    _D_STEP_WORD_LM = gate.word_lm_train_step
    gate.word_lm_train_step = _cloning_word_lm_step
    try:
        import djinn_emformer_rtt_gate as em
        _D_STEP_EMFORMER = em.emformer_stream_step
        em.emformer_stream_step = _cloning_emformer_step
    except Exception:
        pass


def _d_isolation_live(module):
    """Row 2: report live objects as if they were the published state."""

    def read_state(self):
        import oracle
        if self.workload == "rnn_word_lm":
            value = {"params": {n: p.detach()
                                for n, p in self.gate._MODEL.named_parameters()},
                     "hidden": [self.live.hidden[0], self.live.hidden[1]],
                     "step": 0}
        else:
            value = {"state": self.live.state,
                     "hypos": [[[int(t) for t in h[0]], h[1], h[2], float(h[3])]
                               for h in self.live.hypos]}
        observation = oracle.observe(self.workload, value)
        flat = oracle.normalise(self.workload, oracle.flatten(value))
        observation["tensors_cpu"] = {k: v.detach().cpu() for k, v in flat.items()}
        observation["metadata"] = {}
        observation["produced_by"] = None
        observation["wire"] = {}
        return observation
    module.Worker.read_state = read_state


def _d_no_crash_guard(module):
    """Row 18: swallow the injected pre-publication failure and publish anyway."""
    original = module.Worker.execute

    def execute(self, message):
        if not message.get("fail_before_publish"):
            return original(self, message)
        original(self, {**message, "fail_before_publish": False})
        raise RuntimeError("injected failure before publication")
    module.Worker.execute = execute


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

_plant("r_alias_clone", rows=[1], arm="ray",
       must_fail=["alias_topology"])({"actor": _r_alias_clone})
_plant("r_isolation_live", rows=[2], arm="ray",
       must_fail=["caller_isolation"])({"actor": _r_isolation_live})
# NOTE: actor-scope plants must patch MODULE functions. Ray's generated actor
# class does not resolve patched class attributes, so a `Class.method = ...`
# plant silently does nothing -- which was found by running it and seeing the
# case still pass. That is the plant mechanism catching a defect in itself.
_plant("r_decoder_unsafe", rows=[3], arm="ray",
       must_fail=["decoder_type_closure"])({"driver": _r_decoder_unsafe,
                                           "actor": _r_decoder_unsafe})
_plant("r_no_digest_verify", rows=[4], arm="ray",
       must_fail=["store_corruption_refused"])({"driver": _r_no_digest_verify})
_plant("r_no_bounds", rows=[5], arm="ray",
       must_fail=["oversized_state_refused", "over_nested_state_refused"])(
           {"driver": _r_no_bounds, "actor": _r_no_bounds})
_plant("r_no_session_check", rows=[7], arm="ray",
       must_fail=["wrong_session_refused", "wrong_continuation_refused"])(
           {"driver": _r_no_session_check})
_plant("r_identity_ignores_binds", rows=[8], arm="ray",
       must_fail=["changed_bind_changes_identity"])(
           {"driver": _r_identity_ignores_binds, "actor": _r_identity_ignores_binds})
_plant("r_request_key_ignores_inputs", rows=[9], arm="ray",
       must_fail=["same_id_different_request"])(
           {"driver": _r_request_key_ignores_inputs})
_plant("r_no_producer_check", rows=[10], arm="ray",
       must_fail=["wrong_producer_refused", "producer_absent_refused"])(
           {"driver": _r_no_producer_check})
_plant("r_no_cas", rows=[11, 16], arm="ray",
       must_fail=["stale_version_refused", "concurrent_writers"])(
           {"driver": _r_no_cas})
_plant("r_no_receipts", rows=[13, 14, 15], arm="ray",
       must_fail=["ack_loss_replay", "duplicate_delivery"])({"driver": _r_no_receipts})
_plant("r_no_epoch_fence", rows=[17], arm="ray",
       must_fail=["stale_epoch_refused"])({"driver": _r_no_epoch_fence})
_plant("r_no_abort", rows=[18], arm="ray",
       must_fail=["crash_before_publish"])({"driver": _r_no_abort})
_plant("r_rng_allowed", rows=[20], arm="ray",
       must_fail=["rng_declared_refused"])({"driver": _r_rng_allowed,
                                            "actor": _r_rng_allowed})

_plant("d_alias_clone", rows=[1], arm="djinn",
       must_fail=["alias_topology"])({"worker": _d_alias_clone})
_plant("d_isolation_live", rows=[2], arm="djinn",
       must_fail=["caller_isolation"])({"worker": _d_isolation_live})
_plant("d_no_crash_guard", rows=[18], arm="djinn",
       must_fail=["crash_before_publish"])({"worker": _d_no_crash_guard})


# Arm D rows whose mechanism is inside Djinn's frozen core. Non-vacuity is
# demonstrated by the repository's own planted-defect and falsifier tests, which
# the runner re-runs and records rather than re-planting here.
ARM_D_CITED_NON_VACUITY: dict[int, list[str]] = {
    3: ["tests/test_continuation_bundle.py", "tests/test_continuation_api_frozen.py"],
    4: ["tests/test_continuation_bundle.py"],
    5: ["tests/test_continuation_bundle.py", "tests/test_manifest_bounds_equivalence.py"],
    7: ["tests/test_registered_transition.py"],
    8: ["tests/test_transition_registry.py", "tests/test_identity_coverage.py"],
    9: ["tests/test_identity_coverage.py", "tests/test_registered_transition.py"],
    10: ["tests/test_producer_provenance.py"],
    11: ["tests/test_registered_transition.py"],
    12: ["tests/test_registered_transition.py"],
    13: ["tests/test_registered_transition.py"],
    14: ["tests/test_registered_transition.py"],
    15: ["tests/test_registered_transition.py"],
    16: ["tests/test_registered_transition.py"],
    17: [],   # no mechanism exists in Arm D; recorded as absent coverage, not tested
    20: ["tests/test_transition_registry.py", "tests/test_continuation_api_frozen.py"],
}
