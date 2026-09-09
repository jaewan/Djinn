"""The common correctness harness. Same cases, same oracle, both arms.

Harness code: counted in neither arm (G4 v2 §3). Every case is defined once and
run against `DjinnArm` and `RayArm` through the same interface, so a difference in
outcome is a difference in the arms, not in what they were asked to do.

Three suites:

* **equivalence** -- the six-axis oracle against a native reference run: outputs,
  values, alias topology, metadata, and the same after a pause/restore;
* **adversarial** -- the frozen guarantee matrix's per-boundary rows: retry,
  duplicate delivery, request identity, CAS, epochs, crash before publication,
  session/continuation/step/producer identity, caller isolation, store corruption;
* **decoder** -- the rows that live in the decoder rather than in a boundary:
  bounds, type closure, non-finite metadata, declared-RNG refusal.

A case that expects a refusal asserts the **semantic** class from `refusals.py`,
not the exception type, and records the raw type and message either way. A case
that expects a refusal and gets success fails; a case that gets a refusal of the
wrong semantic class also fails -- `other` is never accepted as a match.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

HERE = Path(__file__).resolve().parent
for path in (str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import oracle          # noqa: E402
import refusals        # noqa: E402
import workloads       # noqa: E402
from arm_d import ArmDRefused, DjinnArm      # noqa: E402


@dataclass
class CaseResult:
    name: str
    arm: str
    workload: str
    passed: bool | None            # None = not applicable to this arm
    detail: str = ""
    semantic: str | None = None
    raw_error: str | None = None
    covered: bool = True           # False = the arm has no mechanism for the row
    row: int | None = None

    def as_dict(self) -> dict:
        return dict(name=self.name, arm=self.arm, workload=self.workload,
                    passed=self.passed, detail=self.detail, semantic=self.semantic,
                    raw_error=self.raw_error, covered=self.covered, row=self.row)


@dataclass
class Suite:
    results: list[CaseResult] = field(default_factory=list)

    def add(self, result: CaseResult) -> CaseResult:
        self.results.append(result)
        return result


def semantic_of(exc: BaseException) -> tuple[str, str]:
    if isinstance(exc, ArmDRefused):
        return exc.semantic, f"{exc.error_name}: {exc.message}"
    return (refusals.classify(type(exc).__name__, str(exc)),
            f"{type(exc).__name__}: {exc}")


def expect_refusal(name: str, arm, workload: str, expected: str,
                   action: Callable[[], Any], *, row: int | None = None) -> CaseResult:
    try:
        action()
    except BaseException as exc:                                   # noqa: BLE001
        got, raw = semantic_of(exc)
        return CaseResult(name, arm.name, workload, got == expected,
                          f"expected {expected}, got {got}", got, raw, row=row)
    return CaseResult(name, arm.name, workload, False,
                      f"expected {expected}, but the operation SUCCEEDED", row=row)


def expect_ok(name: str, arm, workload: str, action: Callable[[], Any],
              check: Callable[[Any], tuple[bool, str]],
              *, row: int | None = None) -> CaseResult:
    try:
        value = action()
    except BaseException as exc:                                   # noqa: BLE001
        got, raw = semantic_of(exc)
        return CaseResult(name, arm.name, workload, False,
                          f"unexpected refusal: {raw}", got, raw, row=row)
    passed, detail = check(value)
    return CaseResult(name, arm.name, workload, passed, detail, row=row)


# ---------------------------------------------------------------- arm factory


def make_arm(kind: str, workload: str, *, db_dir: Path, session: str = "g4",
             continuation: str = "c0", tag: str = "", plant: str | None = None):
    if kind == "djinn":
        return DjinnArm(workload=workload, session=session,
                        continuation=continuation, plant=plant)
    import ray_transactional as rt
    module = {"rnn_word_lm": "arm_r_word_lm.py",
              "emformer_online_asr": "arm_r_emformer.py"}[workload]
    db = db_dir / f"ray_{workload}_{tag or 'a'}.db"
    if db.exists():
        db.unlink()
    for suffix in ("-wal", "-shm"):
        extra = Path(str(db) + suffix)
        if extra.exists():
            extra.unlink()
    arm = rt.RayArm(module_path=str(HERE / module), workload=workload, db_path=db,
                    session=session, continuation=continuation, plant=plant)
    return arm


def arm_inputs(workload: str, boundary: int, features=None) -> dict:
    if workload == "rnn_word_lm":
        return {}
    f, l = features[boundary - 1]
    return {"features": f, "length": l}


# ---------------------------------------------------------------- native reference


def native_reference(workload: str, device: torch.device, boundaries: int) -> dict:
    """The uninterrupted native run both arms are compared against."""
    if workload == "rnn_word_lm":
        lm = workloads.build_word_lm(device, warm_up=True)
        losses = [workloads.native_word_lm_step(lm, step)
                  for step in range(1, boundaries + 1)]
        state = {"params": {n: p.detach() for n, p in lm.model.named_parameters()},
                 "hidden": [lm.hidden[0].detach(), lm.hidden[1].detach()],
                 "step": boundaries + 1}
        observation = oracle.observe(workload, state)
        return {"outputs": [{"loss": v} for v in losses], "observation": observation,
                "metadata": {"step": boundaries + 1}}

    em = workloads.build_emformer(device, n_chunks=boundaries + 4)
    tokens = []
    for f, l in em.features[:boundaries]:
        with torch.no_grad():
            em.hypos, em.state = em.decoder.infer(
                f, l, workloads.BEAM_WIDTH, state=em.state, hypothesis=em.hypos)
        tokens.append({"tokens": [int(t) for t in em.hypos[0][0]]})
    state = {"state": em.state,
             "hypos": [[[int(t) for t in h[0]], h[1], h[2], float(h[3])]
                       for h in em.hypos]}
    return {"outputs": tokens, "observation": oracle.observe(workload, state),
            "metadata": {"beam_tokens": [[int(t) for t in h[0]] for h in em.hypos]},
            "features": em.features}


# ---------------------------------------------------------------- equivalence


def run_equivalence(kind: str, workload: str, native: dict, boundaries: int,
                    db_dir: Path, suite: Suite, plant: str | None = None) -> None:
    features = native.get("features")
    arm = make_arm(kind, workload, db_dir=db_dir, tag="equiv", plant=plant)
    try:
        arm.seed()
        outputs = []
        for boundary in range(1, boundaries + 1):
            receipt = arm.execute(op_id=f"b{boundary}",
                                  inputs=arm_inputs(workload, boundary, features))
            outputs.append(receipt["outputs"])
        observation = arm.read_state()

        if kind == "ray":
            leaked = arm.ray.get(arm.actor.djinn_modules.remote())
            suite.add(CaseResult(
                "arm_r_imports_no_djinn", arm.name, workload, not leaked,
                f"djinn modules in the actor process: {leaked}", row=None))

        suite.add(CaseResult(
            "native_equivalence_outputs", arm.name, workload,
            _outputs_match(workload, outputs, native["outputs"]),
            f"arm={_summary(workload, outputs)} native={_summary(workload, native['outputs'])}",
            row=None))
        suite.add(CaseResult(
            "alias_topology", arm.name, workload,
            observation["alias"]["digest"] == native["observation"]["alias"]["digest"],
            f"arm groups={observation['alias']['storage_group_count']} shared="
            f"{len(observation['alias']['shared_storage_groups'])} native groups="
            f"{native['observation']['alias']['storage_group_count']} shared="
            f"{len(native['observation']['alias']['shared_storage_groups'])}",
            row=1))
        suite.add(CaseResult(
            "value_equivalence", arm.name, workload,
            observation["value_digest"] == native["observation"]["value_digest"],
            f"arm={observation['value_digest'][:12]} "
            f"native={native['observation']['value_digest'][:12]}",
            row=None))
        suite.add(CaseResult(
            "tensor_names_equal", arm.name, workload,
            observation["names"] == native["observation"]["names"],
            f"arm {observation['tensor_count']} tensors, native "
            f"{native['observation']['tensor_count']}", row=None))

        # pause / restore: a fresh incarnation seeded from the published state
        # continues, and the whole run still matches the native reference.
        # `restart_worker` itself can fail under a planted defect, so it is inside
        # the try: a plant must produce a failed case, never a crashed child.
        try:
            successor = arm.restart_worker()
            resumed = successor.execute(
                op_id="resumed",
                inputs=arm_inputs(workload, boundaries, features))
            suite.add(CaseResult(
                "pause_restore_executes", arm.name, workload, True,
                f"resumed after restore, outputs={resumed['outputs']}", row=None))
            successor.stop()
        except BaseException as exc:                                # noqa: BLE001
            got, raw = semantic_of(exc)
            suite.add(CaseResult("pause_restore_executes", arm.name, workload,
                                 False, f"refused: {raw}", got, raw))
        return {"transport_bytes": list(arm.bytes_moved),
                "capture_bytes": list(arm.capture_bytes)}
    finally:
        arm.stop()


def _outputs_match(workload: str, arm_outputs, native_outputs) -> bool:
    if workload == "rnn_word_lm":
        return [round(o["loss"], 6) for o in arm_outputs] == \
               [round(o["loss"], 6) for o in native_outputs]
    return [list(o["tokens"]) for o in arm_outputs] == \
           [list(o["tokens"]) for o in native_outputs]


def _summary(workload: str, outputs) -> str:
    if workload == "rnn_word_lm":
        return str([round(o["loss"], 4) for o in outputs][:4])
    return str([len(o["tokens"]) for o in outputs][:6])


# ---------------------------------------------------------------- adversarial


def run_adversarial(kind: str, workload: str, native: dict, db_dir: Path,
                    suite: Suite, plant: str | None = None) -> None:
    features = native.get("features")
    inputs = lambda b=1: arm_inputs(workload, b, features)          # noqa: E731

    # --- a fresh arm with no producer yet: rows 10 (absent-producer refusal)
    arm = make_arm(kind, workload, db_dir=db_dir, tag="seeded", plant=plant)
    try:
        arm.seed()
        suite.add(expect_refusal(
            "producer_absent_refused", arm, workload, refusals.IDENTITY_MISMATCH,
            lambda: arm.execute(op_id="p0", inputs=inputs(),
                                expected_producer="0" * 64), row=10))
    finally:
        arm.stop()

    # --- one arm, one boundary run, then the refusal cases against it
    arm = make_arm(kind, workload, db_dir=db_dir, tag="adv", plant=plant)
    try:
        arm.seed()
        v0 = dict(arm.versions)
        first = arm.execute(op_id="b1", inputs=inputs(1))
        v1 = dict(arm.versions)
        digest_after_first = arm.read_state()["value_digest"]

        # row 14/15: acknowledgement loss and duplicate delivery
        try:
            arm.execute(op_id="ack", inputs=inputs(2), expected_versions=v1,
                        drop_reply=True)
            suite.add(CaseResult("ack_loss_injected", arm.name, workload, False,
                                 "drop_reply did not raise"))
        except ConnectionError:
            try:
                replay = arm.execute(op_id="ack", inputs=inputs(2),
                                     expected_versions=v1)
                v2 = dict(arm.versions)
                advanced_once = all(v2[k] == v1[k] + 1 for k in v1)
                suite.add(CaseResult(
                    "ack_loss_replay", arm.name, workload,
                    bool(replay.get("replayed")) and advanced_once,
                    f"replayed={replay.get('replayed')} versions {v1} -> {v2}",
                    row=14))
            except BaseException as exc:                            # noqa: BLE001
                got, raw = semantic_of(exc)
                suite.add(CaseResult(
                    "ack_loss_replay", arm.name, workload, False,
                    f"the retry was refused instead of replayed: {raw}", got, raw,
                    row=14))
        v2 = dict(arm.versions)

        # A retry may be REFUSED rather than replayed once the receipt table is
        # switched off, so this is caught rather than allowed to abort the run: a
        # planted defect must show up as a failed case, not as a crashed child.
        again = arm.execute(op_id="dup", inputs=inputs(3), expected_versions=v2)
        v3 = dict(arm.versions)
        try:
            repeat = arm.execute(op_id="dup", inputs=inputs(3), expected_versions=v2)
            v4 = dict(arm.versions)
            suite.add(CaseResult(
                "duplicate_delivery", arm.name, workload,
                bool(repeat.get("replayed")) and v4 == v3
                and repeat["outputs"] == again["outputs"],
                f"replayed={repeat.get('replayed')} versions {v3} -> {v4}", row=15))
        except BaseException as exc:                                # noqa: BLE001
            got, raw = semantic_of(exc)
            suite.add(CaseResult("duplicate_delivery", arm.name, workload, False,
                                 f"the retry was refused instead of replayed: {raw}",
                                 got, raw, row=15))

        # row 9: the same operation id with a different request must not be
        # answered from the receipt table.
        suite.add(expect_refusal(
            "same_id_different_request", arm, workload, refusals.RECEIPT_COLLISION
            if kind == "djinn" else refusals.IDENTITY_MISMATCH,
            lambda: arm.execute(op_id="dup", inputs=inputs(4),
                                expected_versions=dict(arm.versions)), row=9))

        # row 11/16: a stale expected version loses
        suite.add(expect_refusal(
            "stale_version_refused", arm, workload, refusals.VERSION_CONFLICT,
            lambda: arm.execute(op_id="stale", inputs=inputs(5),
                                expected_versions=v0), row=11))

        # row 16: two writers from one snapshot; the second must lose and the
        # state must have advanced exactly once.
        snapshot = dict(arm.versions)
        winner = arm.execute(op_id="w1", inputs=inputs(6), expected_versions=snapshot)
        after_winner = dict(arm.versions)
        loser = expect_refusal(
            "concurrent_writers", arm, workload, refusals.VERSION_CONFLICT,
            lambda: arm.execute(op_id="w2", inputs=inputs(6),
                                expected_versions=snapshot), row=16)
        loser.detail += (f"; winner advanced {snapshot} -> {after_winner}, "
                         f"loser refused, outputs={winner['outputs']}")
        suite.add(loser)

        # row 7: identity of the stored state against the request
        suite.add(expect_refusal(
            "wrong_session_refused", arm, workload, refusals.IDENTITY_MISMATCH,
            lambda: arm.execute(op_id="ws", inputs=inputs(7), session="intruder",
                                expected_versions=dict(arm.versions)), row=7))
        suite.add(expect_refusal(
            "wrong_continuation_refused", arm, workload, refusals.IDENTITY_MISMATCH,
            lambda: arm.execute(op_id="wc", inputs=inputs(7), continuation="other",
                                expected_versions=dict(arm.versions)), row=7))
        # row 8: a request that names a different deployed step
        suite.add(expect_refusal(
            "wrong_step_digest_refused", arm, workload, refusals.IDENTITY_MISMATCH,
            lambda: arm.execute(op_id="wd", inputs=inputs(7), step_digest="0" * 64,
                                expected_versions=dict(arm.versions)), row=8))
        # row 10: provenance, asked for and wrong
        suite.add(expect_refusal(
            "wrong_producer_refused", arm, workload, refusals.IDENTITY_MISMATCH,
            lambda: arm.execute(op_id="wp", inputs=inputs(7),
                                expected_producer="1" * 64,
                                expected_versions=dict(arm.versions)), row=10))

        # row 18: crash before publication leaves published state untouched
        before = arm.read_state()["value_digest"]
        crashed = expect_refusal(
            "crash_before_publish", arm, workload, refusals.INJECTED_FAILURE,
            lambda: arm.execute(op_id="crash", inputs=inputs(7),
                                expected_versions=dict(arm.versions),
                                fail_before_publish=True), row=18)
        after = arm.read_state()["value_digest"]
        crashed.passed = bool(crashed.passed) and before == after
        crashed.detail += f"; state digest {before[:8]} -> {after[:8]}"
        suite.add(crashed)
        # and the arm still works afterwards
        suite.add(expect_ok(
            "usable_after_crash", arm, workload,
            lambda: arm.execute(op_id="afterc", inputs=inputs(7),
                                expected_versions=dict(arm.versions)),
            lambda r: (True, f"outputs={r['outputs']}"), row=18))

        # row 2: mutating live objects must not change published state
        before = arm.read_state()["value_digest"]
        arm.poison()
        after = arm.read_state()["value_digest"]
        suite.add(CaseResult("caller_isolation", arm.name, workload,
                             before == after,
                             f"published digest {before[:8]} -> {after[:8]} after "
                             "the live objects were overwritten", row=2))

        # row 4: the stored digest must bind the stored bytes
        suite.add(expect_refusal(
            "store_corruption_refused", arm, workload, refusals.IDENTITY_MISMATCH
            if kind == "ray" else refusals.BOUND_EXCEEDED,
            lambda: (arm.corrupt(), arm.read_state()), row=4))
        suite.add(CaseResult("first_boundary_outputs", arm.name, workload, True,
                             f"{first['outputs']} digest {digest_after_first[:8]}"))
    finally:
        arm.stop()

    # row 17: a stale incarnation must not be able to publish
    arm = make_arm(kind, workload, db_dir=db_dir, tag="epoch", plant=plant)
    try:
        arm.seed()
        arm.execute(op_id="e1", inputs=inputs(1))
        try:
            successor = arm.restart_worker()
        except BaseException as exc:                                # noqa: BLE001
            got, raw = semantic_of(exc)
            suite.add(CaseResult("stale_epoch_refused", arm.name, workload, False,
                                 f"restart itself failed: {raw}", got, raw, row=17))
            return
        if kind == "djinn":
            # Djinn's version authority is the in-process store, so two
            # incarnations hold two independent authorities and there is nothing
            # for a stale one to be fenced BY. Recorded as absent coverage rather
            # than emulated by the harness.
            outcome = None
            try:
                arm.execute(op_id="e2", inputs=inputs(2),
                            expected_versions=dict(arm.versions))
                outcome = "the stale incarnation published"
            except BaseException as exc:                            # noqa: BLE001
                outcome = f"refused, but not by a fence: {semantic_of(exc)[1]}"
            suite.add(CaseResult(
                "stale_epoch_refused", arm.name, workload, None,
                f"no cross-incarnation fencing mechanism exists in Arm D: {outcome}",
                covered=False, row=17))
        else:
            suite.add(expect_refusal(
                "stale_epoch_refused", arm, workload, refusals.EPOCH_FENCED,
                lambda: arm.execute(op_id="e2", inputs=inputs(2),
                                    expected_versions=dict(arm.versions)), row=17))
            suite.add(expect_ok(
                "successor_can_publish", arm, workload,
                lambda: successor.execute(op_id="e3", inputs=inputs(2),
                                          expected_versions=dict(successor.versions)),
                lambda r: (True, f"outputs={r['outputs']}"), row=17))
        successor.stop()
    finally:
        arm.stop()


# ---------------------------------------------------------------- decoder suite


class _Outside:
    """A type outside any closed state vocabulary. Used only as a probe."""

    def __init__(self):
        self.marker = "arbitrary object"


def _deep(depth: int):
    value: Any = 1
    for _ in range(depth):
        value = [value]
    return value


# Probe sizes are LITERALS, not the arms' own bound constants. A plant that raises
# a bound must not also enlarge the probe -- `r_no_bounds` sets MAX_TENSORS to 2**30,
# and a probe of `MAX_TENSORS + 1` tensors would have tried to build a billion of
# them. Found by running it. The probe must exceed both arms' real limits and
# nothing more.
PROBE_TENSORS = 8193          # both arms cap tensors at 8192
PROBE_DEPTH = 72              # Djinn caps metadata depth at 32, manifest at 64


class _Named:
    """Stands in for an arm so `expect_refusal` can report a name."""

    def __init__(self, name):
        self.name = name


def run_decoder(kind: str, suite: Suite, plant: str | None = None) -> None:
    """Rows that live in the decoder and in identity, not in a boundary.

    Run directly against each arm's own decoder and identity functions, in the
    driver process. Arm D's mechanisms are Djinn's frozen core, so its plants are
    not applied here (there are none of driver scope); its non-vacuity is by
    citation -- see `plants.ARM_D_CITED_NON_VACUITY`.
    """
    arm = _Named(kind if kind == "ray" else "djinn")
    if plant:
        import plants
        plants.apply(plant, "driver")

    if kind == "ray":
        import ray_transactional as rt

        many = {f"t{i}": torch.zeros(1) for i in range(PROBE_TENSORS)}
        suite.add(expect_refusal(
            "oversized_state_refused", arm, "-", refusals.BOUND_EXCEEDED,
            lambda: rt.encode_state(many), row=5))
        suite.add(expect_refusal(
            "over_nested_state_refused", arm, "-", refusals.BOUND_EXCEEDED,
            lambda: rt.encode_state({"deep": _deep(PROBE_DEPTH)}), row=5))

        import io as _io
        buffer = _io.BytesIO()
        torch.save({"x": _Outside()}, buffer)
        blob = buffer.getvalue()
        suite.add(expect_refusal(
            "decoder_type_closure", arm, "-", refusals.UNSUPPORTED_STATE,
            lambda: rt.decode_state(blob, torch.device("cpu")), row=3))
        suite.add(expect_refusal(
            "non_finite_metadata_refused", arm, "-", refusals.UNSUPPORTED_STATE,
            lambda: rt.encode_state({"score": float("nan")}), row=6))
        suite.add(expect_refusal(
            "rng_declared_refused", arm, "-", refusals.UNSUPPORTED_STATE,
            lambda: rt.step_identity(run_decoder, dependencies={}, binds={},
                                     generators_consumed=("cuda",)), row=20))
        left = rt.step_identity(run_decoder, dependencies={}, binds={"lr": "20"})
        right = rt.step_identity(run_decoder, dependencies={}, binds={"lr": "10"})
        suite.add(CaseResult("changed_bind_changes_identity", arm.name, "-",
                             left != right,
                             f"{left[:12]} vs {right[:12]}", row=8))
        return

    from djinn.core.continuation_bundle import build_continuation
    from djinn.core.transition_registry import TransitionRegistry

    many = {f"t{i}": torch.zeros(1) for i in range(PROBE_TENSORS)}
    suite.add(expect_refusal(
        "oversized_state_refused", arm, "-", refusals.BOUND_EXCEEDED,
        lambda: build_continuation(session_id="s", continuation_id="c",
                                   tensors=many, metadata={}), row=5))
    suite.add(expect_refusal(
        "over_nested_state_refused", arm, "-", refusals.BOUND_EXCEEDED,
        lambda: build_continuation(session_id="s", continuation_id="c",
                                   tensors={"t": torch.zeros(1)},
                                   metadata={"deep": _deep(PROBE_DEPTH)}), row=5))
    suite.add(expect_refusal(
        "decoder_type_closure", arm, "-", refusals.BOUND_EXCEEDED,
        lambda: build_continuation(session_id="s", continuation_id="c",
                                   tensors={"t": torch.zeros(1)},
                                   metadata={"x": _Outside()}), row=3))
    suite.add(expect_refusal(
        "non_finite_metadata_refused", arm, "-", refusals.BOUND_EXCEEDED,
        lambda: build_continuation(session_id="s", continuation_id="c",
                                   tensors={"t": torch.zeros(1)},
                                   metadata={"score": float("nan")}), row=6))

    def _register_rng():
        registry = TransitionRegistry()
        return registry.register(name="sampling", implementation=run_decoder,
                                 input_schema={}, output_schema={},
                                 generators_consumed=("cuda",))
    suite.add(expect_refusal(
        "rng_declared_refused", arm, "-", refusals.UNSUPPORTED_STATE,
        _register_rng, row=20))

    def _digest_with(binds):
        registry = TransitionRegistry()
        return registry.register(name="probe", implementation=run_decoder,
                                 input_schema={}, output_schema={},
                                 binds=binds).digest
    left, right = _digest_with({"lr": "20"}), _digest_with({"lr": "10"})
    suite.add(CaseResult("changed_bind_changes_identity", arm.name, "-",
                         left != right, f"{left[:12]} vs {right[:12]}", row=8))
