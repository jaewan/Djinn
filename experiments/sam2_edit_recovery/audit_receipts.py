"""Independently grade raw loopback receipts against the frozen SAM oracle.

This program imports neither serving arm nor the harness. It checks exact
returned mask bytes, hashes captured by the harness at the upstream output,
request identities, fault/event order, decoder work, commits, and the complete
set of required offers. A missing, late, malformed, or refused offer is kept
and fails the corresponding check; a committed but unrecoverable reply fails.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def accepts_mask(raw, expected):
    """Exact-byte scoring rule also exercised with real negative controls."""
    return len(raw) == expected["mask_bytes"] and digest(raw) == expected["mask_sha256"]


class Auditor:
    def __init__(self, root, trial, oracle, protocol, ready):
        self.root, self.trial, self.oracle, self.protocol, self.ready = root, trial, oracle, protocol, ready
        self.failures, self.passed, self.negative_controls = [], 0, {}
        self.offers = read_jsonl(root / trial / "offers.jsonl")
        self.events = read_jsonl(root / trial / "events.jsonl")

    def check(self, condition, message):
        if condition:
            self.passed += 1
        else:
            self.failures.append(message)
        return bool(condition)

    def offer(self, scenario, label, session=None):
        found = [r for r in self.offers if r.get("scenario") == scenario and r.get("label") == label
                 and (session is None or r.get("request", {}).get("session_id") == session)]
        if not self.check(len(found) == 1, f"{scenario}/{label}/{session}: expected one offer, got {len(found)}"):
            return None
        return found[0]

    def event(self, kind, session=None, attempt=None, **fields):
        return [e for e in self.events if e.get("event") == kind
                and (session is None or e.get("session_id") == session)
                and (attempt is None or e.get("attempt") == attempt)
                and all(e.get(k) == v for k, v in fields.items())]

    def delivered(self, offer, status="ok", revision=None, code=None):
        if offer is None:
            return None
        name = f"{offer.get('scenario')}/{offer.get('label')}"
        if not self.check(offer.get("delivery") == "received", f"{name}: delivery {offer.get('delivery')}, error {offer.get('transport_error')}"):
            return None
        response = offer.get("response")
        if not self.check(isinstance(response, dict), f"{name}: missing response"):
            return None
        self.check(response.get("status") == status, f"{name}: status {response.get('status')}, expected {status}")
        if revision is not None:
            self.check(response.get("revision") == revision, f"{name}: revision {response.get('revision')}, expected {revision}")
        if code is not None:
            self.check(response.get("code") == code, f"{name}: code {response.get('code')}, expected {code}")
        return response

    def mask(self, offer, episode, phase, frame, obj, revision, *, check_event=True):
        response = self.delivered(offer, revision=revision)
        if response is None:
            return
        if phase.startswith("tracked_frame_"):
            values = [v for v in response.get("frames", []) if v.get("frame") == frame]
            if not self.check(len(values) == 1, f"{offer['scenario']}/{offer['label']}: missing unique frame {frame}"):
                return
            value = values[0]
            event_phase = "tracked"
        else:
            value = response
            event_phase = "edit_preview"
        expected = self.oracle["references"][episode][phase]
        name = f"{offer['scenario']}/{offer['label']}/{phase}"
        self.check(value.get("frame") == frame and value.get("object_id") == obj, f"{name}: wrong frame/object identity")
        self.check(value.get("shape") == expected["shape"], f"{name}: wrong mask shape")
        self.check(value.get("mask_bytes") == expected["mask_bytes"], f"{name}: wrong mask length")
        rel = value.get("mask_file", "")
        try:
            path = (self.root / rel).resolve()
            if not path.is_relative_to((self.root / "masks").resolve()):
                raise ValueError("mask path is outside masks")
            raw = zlib.decompress(path.read_bytes())
            got_hash = digest(raw)
            self.check(len(raw) == expected["mask_bytes"] and set(raw) <= {0, 1}, f"{name}: invalid mask bytes")
            self.check(got_hash == value.get("mask_sha256"), f"{name}: receipt hash is not the delivered bytes")
            self.check(accepts_mask(raw, expected), f"{name}: delivered mask differs from isolated oracle")
        except (OSError, ValueError, zlib.error) as exc:
            self.check(False, f"{name}: invalid saved mask {exc}")
        if check_event:
            req = offer["request"]
            records = self.event("logits", req["session_id"], req["attempt"], phase=event_phase, frame=frame, object_id=obj)
            self.check(len(records) == 1, f"{name}: expected one upstream logit observation, got {len(records)}")
            for record in records:
                self.check(record.get("shape") == expected["shape"], f"{name}: observed logit shape differs")
                self.check(record.get("logit_sha256") == expected["logit_sha256"], f"{name}: full-resolution logits differ from oracle")
                self.check(record.get("mask_sha256") == expected["mask_sha256"], f"{name}: model-observed mask differs")
                if str(self.ready.get("device", "")).startswith("cuda"):
                    self.check(str(record.get("logit_source_device", "")).startswith("cuda") and
                               record.get("harness_logit_d2h_bytes") == expected["logit_bytes"],
                               f"{name}: harness logit device-to-host transfer was not recorded")

    def mask_track(self, offer, episode, revision, obj=2, check_event=True):
        response = offer and offer.get("response") or {}
        self.check(len(response.get("frames", [])) == 2, f"{offer and offer.get('scenario')}/{offer and offer.get('label')}: must return exactly two frames")
        for frame in (0, 1):
            self.mask(offer, episode, f"tracked_frame_{frame}", frame, obj, revision, check_event=check_event)

    def count(self, kind, session, attempt, n, **fields):
        found = self.event(kind, session, attempt, **fields)
        self.check(len(found) == n, f"{session}/{attempt}: {kind} count {len(found)} != {n}, filter {fields}")
        return found

    def same_attempt(self, first, second):
        if first is None or second is None:
            return
        keys = ("op", "worker_incarnation", "session_id", "session_epoch", "attempt",
                "base_revision", "payload", "payload_digest")
        self.check(all(first["request"].get(k) == second["request"].get(k) for k in keys),
                   f"{first['scenario']}: {first['label']} and {second['label']} did not submit identical attempts")

    def conflicting_attempt(self, first, second):
        if first is None or second is None:
            return
        keys = ("op", "worker_incarnation", "session_id", "session_epoch", "attempt", "base_revision")
        self.check(all(first["request"].get(k) == second["request"].get(k) for k in keys)
                   and first["request"].get("payload_digest") != second["request"].get("payload_digest"),
                   f"{first['scenario']}: changed request did not reuse the intended identity")

    def reject_controls(self):
        # Grade independently delivered, real model outputs through the very
        # same scorer used above. Both preview and next-frame failures must be
        # detected; checking an oracle-supplied boolean alone would be circular.
        cases = [
            ("omit", "preview", "failure_post_prompt", "initial", None, "edit_2_preview"),
            ("omit", "tracked_frame_1", "failure_post_prompt", "old_state", 1, "tracked_frame_1"),
            ("duplicate", "preview", "race_and_new_intent", "deliberate_second_edit", None, "edit_2_preview"),
            ("duplicate", "tracked_frame_1", "race_and_new_intent", "double_track", 1, "tracked_frame_1"),
        ]
        for label, phase, scenario, offer_label, frame, ref_phase in cases:
            offer = self.offer(scenario, offer_label)
            name = f"{label}/{phase}"
            try:
                response = offer["response"]
                value = response if frame is None else next(v for v in response["frames"] if v["frame"] == frame)
                path = (self.root / value["mask_file"]).resolve()
                if not path.is_relative_to((self.root / "masks").resolve()):
                    raise ValueError("mask path is outside masks")
                raw = zlib.decompress(path.read_bytes())
                expected = self.oracle["references"]["alice_single"][ref_phase]
                accepted = accepts_mask(raw, expected)
                request = offer["request"]
                records = self.event("logits", request["session_id"], request["attempt"],
                                     phase="edit_preview" if frame is None else "tracked", frame=0 if frame is None else frame)
                logit_accepted = len(records) == 1 and records[0].get("logit_sha256") == expected["logit_sha256"]
                self.negative_controls[name] = {"mask_accepted": accepted, "logit_accepted": logit_accepted,
                                                "source_offer": f"{scenario}/{offer_label}"}
                self.check(not accepted, f"scorer accepted {name} mask")
                self.check(len(records) == 1 and not logit_accepted, f"scorer accepted or could not locate {name} logits")
            except (TypeError, KeyError, StopIteration, OSError, ValueError, zlib.error) as exc:
                self.check(False, f"could not grade {name} negative control: {exc}")

    def required(self):
        # Exact multiplicities make silently omitted and spurious offers visible.
        labels = {
            "lost_reply": {"open":2,"alice_initial":1,"alice_correction_dropped":1,"bob_edit":1,
                           "bob_track":1,"bob_track_replay":1,"alice_replay":1,"alice_open_replay":1,
                           "alice_track":1,"close":2,"alice_close_replay":1},
            "failure_post_prompt": {"open":1,"initial":1,"aborted_correction":1,"aborted_attempt_conflict":1,"old_state":1,"fresh_correction":1,"fresh_track":1,"close":1},
            "failure_candidate": {"open":1,"initial":1,"aborted_correction":1,"aborted_attempt_conflict":1,"old_state":1,"fresh_correction":1,"fresh_track":1,"close":1},
            "race_and_new_intent": {"open":1,"initial":1,"race_first":1,"race_second":1,"attempt_conflict":1,"deliberate_second_edit":1,"double_track":1,"close":1},
            "aborted_identical_retry": {"open":1,"initial":1,"aborted":1,"same_attempt_retry":1,"retry_track":1,"close":1},
            "stale_owner": {"open":1,"initial":1,"staged_old_owner":1,"revoke":1,"new_owner_old_state":1,"new_owner_correction":1,"new_owner_track":1,"close":1},
            "reply_budget": {"open":1,"initial":1,"refused_correction":1,"refused_attempt_conflict":1,"initial_replay":1,"after_refusal":1,"close":1},
        }
        actual = Counter((r.get("scenario"), r.get("label")) for r in self.offers)
        expected = Counter({(scenario, label): n for scenario, values in labels.items() for label, n in values.items()})
        for key in sorted(actual.keys() | expected.keys()):
            self.check(actual[key] == expected[key], f"offer {key}: got {actual[key]}, required {expected[key]}")
        self.check([e.get("sequence") for e in self.events] == list(range(1, len(self.events) + 1)), "event sequence has gaps or reordered records")
        identity = {
            "open": ("open", 0), "alice_open_replay": ("open", 0),
            "initial": ("initial", 0), "alice_initial": ("initial", 0), "bob_edit": ("initial", 0),
            "initial_replay": ("initial", 0), "alice_correction_dropped": ("correction", 1),
            "alice_replay": ("correction", 1), "bob_track": ("track", 1), "bob_track_replay": ("track", 1),
            "alice_track": ("track", 2), "aborted_correction": ("abort", 1),
            "aborted_attempt_conflict": ("abort", 1), "old_state": ("observe_old", 1),
            "fresh_correction": ("fresh", 1), "fresh_track": ("track", 2),
            "race_first": ("raced", 1), "race_second": ("raced", 1), "attempt_conflict": ("raced", 1),
            "deliberate_second_edit": ("new-intent", 2), "double_track": ("track", 3),
            "aborted": ("retry", 1), "same_attempt_retry": ("retry", 1), "retry_track": ("track", 2),
            "staged_old_owner": ("staged", 1), "revoke": ("staged", 1),
            "new_owner_old_state": ("observe_owner", 1), "new_owner_correction": ("owner-fresh", 1),
            "new_owner_track": ("track", 2), "refused_correction": ("no-capacity", 1),
            "refused_attempt_conflict": ("no-capacity", 1), "after_refusal": ("observe_refusal", 1),
            "alice_close_replay": ("close", 3),
        }
        closing = {"failure_post_prompt":3, "failure_candidate":3, "race_and_new_intent":4,
                   "aborted_identical_retry":3, "stale_owner":3, "reply_budget":1}
        for r in self.offers:
            req = r.get("request")
            if not isinstance(req, dict):
                self.check(False, f"{r.get('scenario')}/{r.get('label')}: missing request")
                continue
            self.check(req.get("worker_incarnation") == self.ready.get("worker_incarnation"), f"{r.get('scenario')}/{r.get('label')}: wrong worker incarnation")
            if req.get("op") in {"open", "edit", "track", "close"}:
                try:
                    self.check(digest(canonical(req["payload"])) == req.get("payload_digest"), f"{r.get('scenario')}/{r.get('label')}: payload digest mismatch")
                    self.check(isinstance(req.get("attempt"), str) and isinstance(req.get("base_revision"), int) and isinstance(req.get("session_epoch"), int), f"{r.get('scenario')}/{r.get('label')}: incomplete authority identity")
                except (KeyError, TypeError, ValueError):
                    self.check(False, f"{r.get('scenario')}/{r.get('label')}: malformed mutable request")
            label, op = r.get("label"), req.get("op")
            wanted_identity = identity.get(label)
            if label == "close":
                close_base = 2 if r.get("scenario") == "lost_reply" and req.get("session_id") == "lost-bob" else (
                    3 if r.get("scenario") == "lost_reply" else closing.get(r.get("scenario")))
                wanted_identity = ("close", close_base)
            if wanted_identity:
                self.check((req.get("attempt"), req.get("base_revision")) == wanted_identity,
                           f"{r.get('scenario')}/{label}: attempt or base revision differs from protocol")
            expected_epoch = 2 if r.get("scenario") == "stale_owner" and label in {
                "new_owner_old_state", "new_owner_correction", "new_owner_track", "close"} else 1
            self.check(req.get("session_epoch") == expected_epoch,
                       f"{r.get('scenario')}/{label}: wrong session epoch")
            if op == "edit":
                if label == "bob_edit":
                    expected_payload = self.protocol["users"]["bob"]["initial"]
                elif label in {"initial", "alice_initial", "initial_replay"}:
                    expected_payload = self.protocol["users"]["alice"]["initial"]
                else:
                    expected_payload = dict(self.protocol["users"]["alice"]["correction"])
                    if label in {"attempt_conflict", "aborted_attempt_conflict", "refused_attempt_conflict"}:
                        expected_payload["points"] = [[200, 300], [276, 175]]
                self.check(req.get("payload") == expected_payload, f"{r.get('scenario')}/{label}: edit payload differs from frozen protocol")
            if op in {"track", "observe"}:
                self.check(req.get("payload") == {"start_frame": 0}, f"{r.get('scenario')}/{label}: wrong propagation payload")
            if op == "open":
                expected_payload = {"video": "bob" if req.get("session_id") == "lost-bob" else "alice"}
                if r.get("scenario") == "reply_budget":
                    expected_payload["reply_budget"] = 1_000_000
                self.check(req.get("payload") == expected_payload and req.get("base_revision") == 0,
                           f"{r.get('scenario')}/{label}: wrong opening video, budget or revision")
            if op == "close":
                self.check(req.get("payload") == {}, f"{r.get('scenario')}/{label}: wrong close payload")
        for scenario in labels:
            for offer in (r for r in self.offers if r.get("scenario") == scenario and r.get("label") in {"open", "close", "alice_open_replay", "alice_close_replay"}):
                self.delivered(offer)

    def lost_reply(self):
        s = "lost_reply"
        get = lambda label: self.offer(s, label)
        self.mask(get("alice_initial"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        dropped = get("alice_correction_dropped")
        if dropped:
            self.check(dropped.get("delivery") == "lost" and dropped.get("response") is None, "lost reply was not actually dropped")
        self.mask(get("bob_edit"), "bob_single", "edit_1_preview", 0, 1, 1)
        self.mask_track(get("bob_track"), "bob_single", 2, 1)
        self.mask_track(get("bob_track_replay"), "bob_single", 2, 1)
        self.mask(get("alice_replay"), "alice_single", "edit_2_preview", 0, 2, 2)
        self.mask_track(get("alice_track"), "alice_single", 3)
        self.same_attempt(dropped, get("alice_replay"))
        self.same_attempt(get("bob_track"), get("bob_track_replay"))
        self.same_attempt(self.offer(s, "open", "lost-alice"), get("alice_open_replay"))
        self.same_attempt(self.offer(s, "close", "lost-alice"), get("alice_close_replay"))
        self.delivered(get("alice_open_replay"), revision=0)
        self.delivered(get("alice_close_replay"), revision=3)
        self.count("decoder_call", "lost-alice", "correction", 1)
        self.count("upstream_edit", "lost-alice", "correction", 1)
        self.count("commit", "lost-alice", "correction", 1, revision=2)
        self.count("replay", "lost-alice", "correction", 1)
        self.count("replay", "lost-bob", "track", 1)
        self.count("commit", "lost-bob", "track", 1, revision=2)
        self.count("upstream_track_start", "lost-bob", "track", 1)
        self.count("upstream_track_end", "lost-bob", "track", 1)
        drop = self.count("transport_drop_after_commit", "lost-alice", "correction", 1)
        bob = self.event("commit", "lost-bob", "track", revision=2)
        replay = self.event("replay", "lost-alice", "correction")
        if len(drop) == len(bob) == len(replay) == 1:
            self.check(drop[0]["sequence"] < bob[0]["sequence"] < replay[0]["sequence"], "Bob did not complete tracking between drop and Alice recovery")

    def failure(self, stage):
        scenario, session = f"failure_{stage}", f"failure-{stage}"
        get = lambda label: self.offer(scenario, label)
        self.mask(get("initial"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        aborted, conflict = get("aborted_correction"), get("aborted_attempt_conflict")
        self.delivered(aborted, status="error")
        self.delivered(conflict, status="error", code="attempt_conflict")
        self.conflicting_attempt(aborted, conflict)
        self.mask_track(get("old_state"), "alice_initial_only", 1)
        self.mask(get("fresh_correction"), "alice_single", "edit_2_preview", 0, 2, 2)
        self.mask_track(get("fresh_track"), "alice_single", 3)
        self.count("fault_reached", session, "abort", 1, stage=stage, action="abort")
        self.count("decoder_call", session, "abort", 0 if stage == "post_prompt" else 1)
        self.count("upstream_edit", session, "abort", 1)
        self.count("commit", session, "abort", 0)
        self.count("decoder_call", session, "fresh", 1)
        self.count("upstream_edit", session, "fresh", 1)
        self.count("commit", session, "fresh", 1, revision=2)
        if stage == "candidate":
            logs = self.count("logits", session, "abort", 1, phase="edit_preview", frame=0, object_id=2)
            if len(logs) == 1:
                ref = self.oracle["references"]["alice_single"]["edit_2_preview"]
                self.check(logs[0].get("logit_sha256") == ref["logit_sha256"], "candidate fault did not reach the real single-edit logits")

    def race(self):
        s, session = "race_and_new_intent", "race-alice"
        get = lambda label: self.offer(s, label)
        self.mask(get("initial"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        first, second = get("race_first"), get("race_second")
        self.same_attempt(first, second)
        self.mask(first, "alice_single", "edit_2_preview", 0, 2, 2)
        self.mask(second, "alice_single", "edit_2_preview", 0, 2, 2)
        conflict = get("attempt_conflict")
        self.delivered(conflict, status="error", code="attempt_conflict")
        self.conflicting_attempt(first, conflict)
        self.mask(get("deliberate_second_edit"), "alice_double", "edit_3_preview", 0, 2, 3)
        self.mask_track(get("double_track"), "alice_double", 4)
        self.count("decoder_call", session, "raced", 1)
        self.count("upstream_edit", session, "raced", 1)
        self.count("commit", session, "raced", 1, revision=2)
        self.count("replay", session, "raced", 1)
        self.count("decoder_call", session, "new-intent", 1)
        self.count("upstream_edit", session, "new-intent", 1)
        reached = self.count("fault_reached", session, "raced", 1, stage="candidate", action="pause")
        released = self.count("fault_released", session, "raced", 1, stage="candidate")
        if second:
            arrivals = self.event("rpc_received", session, "raced", offer_id=second["request"]["offer_id"])
            if self.check(len(arrivals) == 1, "second race offer not received exactly once") and len(reached) == len(released) == 1:
                self.check(reached[0]["sequence"] < arrivals[0]["sequence"] < released[0]["sequence"], "race did not overlap while the first edit was paused")

    def stale_owner(self):
        s, session = "stale_owner", "stale-alice"
        get = lambda label: self.offer(s, label)
        self.mask(get("initial"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        self.delivered(get("staged_old_owner"), status="error", code="stale_owner")
        revoke = self.delivered(get("revoke"), revision=1)
        if revoke:
            self.check(revoke.get("session_epoch") == 2, "revocation did not transfer authority to epoch 2")
        self.mask_track(get("new_owner_old_state"), "alice_initial_only", 1)
        self.mask(get("new_owner_correction"), "alice_single", "edit_2_preview", 0, 2, 2)
        self.mask_track(get("new_owner_track"), "alice_single", 3)
        self.count("decoder_call", session, "staged", 1)
        self.count("upstream_edit", session, "staged", 1)
        self.count("commit", session, "staged", 0)
        self.count("decoder_call", session, "owner-fresh", 1)
        self.count("upstream_edit", session, "owner-fresh", 1)
        reached = self.count("fault_reached", session, "staged", 1, stage="candidate", action="pause")
        revoked = self.count("authority_revoked", session, "staged", 1, session_epoch=2)
        released = self.count("fault_released", session, "staged", 1, stage="candidate")
        if len(reached) == len(revoked) == len(released) == 1:
            self.check(reached[0]["sequence"] < revoked[0]["sequence"] < released[0]["sequence"], "old authority was not revoked before publication gate released")
        for label in ("new_owner_old_state", "new_owner_correction", "new_owner_track"):
            offer = get(label)
            if offer:
                self.check(offer["request"].get("session_epoch") == 2, f"{label}: expected epoch 2")

    def aborted_identical_retry(self):
        s, session = "aborted_identical_retry", "retry-alice"
        get = lambda label: self.offer(s, label)
        self.mask(get("initial"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        aborted, retried = get("aborted"), get("same_attempt_retry")
        self.delivered(aborted, status="error")
        self.same_attempt(aborted, retried)
        self.mask(retried, "alice_single", "edit_2_preview", 0, 2, 2)
        self.mask_track(get("retry_track"), "alice_single", 3)
        self.count("fault_reached", session, "retry", 1, stage="post_prompt", action="abort")
        self.count("decoder_call", session, "retry", 1)
        self.count("upstream_edit", session, "retry", 2)
        self.count("commit", session, "retry", 1, revision=2)

    def budget(self):
        s, session = "reply_budget", "budget-alice"
        get = lambda label: self.offer(s, label)
        self.mask(get("initial"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        refused_offer, conflict = get("refused_correction"), get("refused_attempt_conflict")
        refused = self.delivered(refused_offer, status="error", revision=1, code="reply_budget_exhausted")
        self.delivered(conflict, status="error", code="attempt_conflict")
        self.conflicting_attempt(refused_offer, conflict)
        if refused:
            self.check(refused.get("execution_started") is False and refused.get("committed") is False, "budget refusal did not report pre-execution refusal")
        self.mask(get("initial_replay"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        self.same_attempt(get("initial"), get("initial_replay"))
        self.mask_track(get("after_refusal"), "alice_initial_only", 1)
        self.count("decoder_call", session, "no-capacity", 0)
        self.count("upstream_edit", session, "no-capacity", 0)
        self.count("execution_start", session, "no-capacity", 0)
        self.count("commit", session, "no-capacity", 0)
        self.count("decoder_call", session, "initial", 1)
        self.count("upstream_edit", session, "initial", 1)
        self.count("commit", session, "initial", 1, revision=1)
        self.count("replay", session, "initial", 1)

    def run(self):
        self.required()
        self.lost_reply()
        self.failure("post_prompt")
        self.failure("candidate")
        self.race()
        self.aborted_identical_retry()
        self.stale_owner()
        self.budget()
        self.reject_controls()
        if self.trial.startswith("djinn-"):
            holds = self.event("request_hold", "lost-alice", "correction")
            self.check(len(holds) >= 2, "Djinn did not hold both the accepted correction and its replay")
            dispatch = self.event("copy", "lost-alice", "correction", stage="dispatch_request_frame")
            self.check(len(dispatch) >= 2, "Djinn did not pass both deliveries through worker dispatch")
            commits = self.event("commit", "lost-alice", "correction", revision=2)
            if len(commits) == 1:
                accounting = commits[0].get("resource_receipt", {})
                self.check(accounting.get("complete_tensor_accounting") is True,
                           "Djinn did not publish a fully accounted continuation")
        if str(self.ready.get("device", "")).startswith("cuda"):
            for operation in ("open", "edit", "track"):
                events = self.event("bob_gpu_allocation", "lost-bob", op=operation)
                self.check(bool(events), f"Bob GPU allocation was not recorded around {operation}")
                for event in events:
                    fields = ("allocated_before_bytes", "allocated_after_bytes", "peak_allocated_bytes", "peak_reserved_bytes")
                    self.check(all(isinstance(event.get(k), int) and event[k] >= 0 for k in fields),
                               f"Bob {operation} GPU allocation event has invalid numbers")
                    if all(isinstance(event.get(k), int) for k in fields):
                        self.check(event["peak_allocated_bytes"] >= max(event["allocated_before_bytes"], event["allocated_after_bytes"])
                                   and event["peak_reserved_bytes"] >= event["peak_allocated_bytes"],
                                   f"Bob {operation} GPU allocation peak is inconsistent")
        return {"trial": self.trial, "passed": not self.failures,
                "passed_checks": self.passed, "failure_count": len(self.failures),
                "failures": self.failures, "negative_controls": self.negative_controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", choices=["native", "djinn"], default=["native", "djinn"])
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    root = args.results.resolve()
    protocol_path = HERE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    oracle = json.loads(args.oracle.read_text())
    if oracle.get("protocol_sha256") != digest(protocol_path.read_bytes()):
        raise ValueError("The oracle was not generated from the frozen protocol")
    for label in ("omit", "duplicate"):
        for phase in ("preview", "tracked_frame_0", "tracked_frame_1"):
            negative = oracle["negative_controls"][label][phase]
            if negative["scorer_accepts_mask"] or negative["logit_hash_matches"]:
                raise ValueError(f"Oracle negative control was accepted: {label}/{phase}")
    results, incarnations = [], []
    for arm in args.arms:
        for number in range(1, args.repeat + 1):
            trial = f"{arm}-{number}"
            try:
                ready = json.loads((root / trial / "ready.json").read_text())
                incarnations.append(ready["worker_incarnation"])
                if ready.get("device") != oracle.get("device"):
                    raise ValueError(f"worker device {ready.get('device')} != oracle device {oracle.get('device')}")
                oracle_placement = oracle.get("placement", {})
                ready_placement = ready.get("placement", {})
                for key in ("offload_video_to_cpu", "offload_state_to_cpu"):
                    if bool(ready_placement.get(key, False)) != bool(oracle_placement.get(key, False)):
                        raise ValueError(f"worker {key} differs from oracle placement")
                results.append(Auditor(root, trial, oracle, protocol, ready).run())
            except Exception as exc:
                results.append({"trial":trial,"passed":False,"failure_count":1,"failures":[repr(exc)]})
    if len(incarnations) != len(set(incarnations)):
        results.append({"trial":"fresh_processes","passed":False,"failure_count":1,"failures":["worker incarnations are not unique"]})
    final = {"auditor":"independent receipt and oracle audit", "oracle":str(args.oracle),
             "passed": bool(results) and all(r["passed"] for r in results), "trials":results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))
    if not final["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
