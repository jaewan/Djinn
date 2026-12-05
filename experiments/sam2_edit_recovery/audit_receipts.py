"""Independently grade raw loopback receipts against the frozen SAM oracle.

This program imports neither serving arm nor the harness. It checks exact
returned mask bytes, hashes captured by the harness at the upstream output,
request identities, fault/event order, decoder work, commits, and the complete
set of required offers. A missing, late, malformed, or refused offer is kept
and fails the corresponding check; a committed but unrecoverable reply fails.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
        self.events_by_offer = defaultdict(list)
        for event in self.events:
            self.events_by_offer[event.get("offer_id")].append(event)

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
        # The client-supplied operation and scenario labels are evidence to check.
        # Each row binds the operation, logical attempt, and expected base revision.
        identity = {
            "open": ("open", "open", 0), "alice_open_replay": ("open", "open", 0),
            "initial": ("edit", "initial", 0), "alice_initial": ("edit", "initial", 0),
            "bob_edit": ("edit", "initial", 0), "initial_replay": ("edit", "initial", 0),
            "alice_correction_dropped": ("edit", "correction", 1), "alice_replay": ("edit", "correction", 1),
            "bob_track": ("track", "track", 1), "bob_track_replay": ("track", "track", 1),
            "alice_track": ("track", "track", 2), "aborted_correction": ("edit", "abort", 1),
            "aborted_attempt_conflict": ("edit", "abort", 1), "old_state": ("observe", "observe_old", 1),
            "fresh_correction": ("edit", "fresh", 1), "fresh_track": ("track", "track", 2),
            "race_first": ("edit", "raced", 1), "race_second": ("edit", "raced", 1),
            "attempt_conflict": ("edit", "raced", 1), "deliberate_second_edit": ("edit", "new-intent", 2),
            "double_track": ("track", "track", 3), "aborted": ("edit", "retry", 1),
            "same_attempt_retry": ("edit", "retry", 1), "retry_track": ("track", "track", 2),
            "staged_old_owner": ("edit", "staged", 1), "revoke": ("revoke", "staged", 1),
            "new_owner_old_state": ("observe", "observe_owner", 1), "new_owner_correction": ("edit", "owner-fresh", 1),
            "new_owner_track": ("track", "track", 2), "refused_correction": ("edit", "no-capacity", 1),
            "refused_attempt_conflict": ("edit", "no-capacity", 1), "after_refusal": ("observe", "observe_refusal", 1),
            "alice_close_replay": ("close", "close", 3),
        }
        sessions = {"failure_post_prompt": "failure-post_prompt", "failure_candidate": "failure-candidate",
                    "race_and_new_intent": "race-alice", "aborted_identical_retry": "retry-alice",
                    "stale_owner": "stale-alice", "reply_budget": "budget-alice"}
        closing = {"failure_post_prompt":3, "failure_candidate":3, "race_and_new_intent":4,
                   "aborted_identical_retry":3, "stale_owner":3, "reply_budget":1}
        for r in self.offers:
            req = r.get("request")
            if not isinstance(req, dict):
                self.check(False, f"{r.get('scenario')}/{r.get('label')}: missing request")
                continue
            self.check(req.get("worker_incarnation") == self.ready.get("worker_incarnation"), f"{r.get('scenario')}/{r.get('label')}: wrong worker incarnation")
            if req.get("op") in {"open", "edit", "track", "close", "observe", "revoke"}:
                try:
                    self.check(digest(canonical(req["payload"])) == req.get("payload_digest"), f"{r.get('scenario')}/{r.get('label')}: payload digest mismatch")
                    self.check(isinstance(req.get("attempt"), str) and type(req.get("base_revision")) is int and type(req.get("session_epoch")) is int, f"{r.get('scenario')}/{r.get('label')}: incomplete authority identity")
                except (KeyError, TypeError, ValueError):
                    self.check(False, f"{r.get('scenario')}/{r.get('label')}: malformed mutable request")
            label, op = r.get("label"), req.get("op")
            scenario, sid = r.get("scenario"), req.get("session_id")
            if scenario == "lost_reply":
                if label in {"open", "close"}:
                    self.check(sid in {"lost-bob", "lost-alice"}, f"{scenario}/{label}: unknown session")
                else:
                    expected_sid = "lost-bob" if label.startswith("bob_") else "lost-alice"
                    self.check(sid == expected_sid, f"{scenario}/{label}: wrong session")
            else:
                self.check(sid == sessions.get(scenario), f"{scenario}/{label}: wrong session")
            self.check(req.get("drop_reply", False) is (label == "alice_correction_dropped"),
                       f"{scenario}/{label}: wrong drop instruction")
            wanted_identity = identity.get(label)
            if label == "close":
                close_base = 2 if r.get("scenario") == "lost_reply" and req.get("session_id") == "lost-bob" else (
                    3 if r.get("scenario") == "lost_reply" else closing.get(r.get("scenario")))
                wanted_identity = ("close", "close", close_base)
            if wanted_identity:
                self.check((op, req.get("attempt"), req.get("base_revision")) == wanted_identity,
                           f"{r.get('scenario')}/{label}: operation, attempt or base revision differs from protocol")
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
            if op in {"close", "revoke"}:
                self.check(req.get("payload") == {}, f"{scenario}/{label}: wrong {op} payload")
            if label in {"open", "close", "alice_open_replay", "alice_close_replay"}:
                response = self.delivered(r, revision=req.get("base_revision"))
                if response and op == "open":
                    self.check(response.get("session_epoch") == 1, f"{scenario}/{label}: wrong opened epoch")
            if (r.get("response") or {}).get("status") == "error" and "revision" in r["response"]:
                self.check(r["response"]["revision"] == req.get("base_revision"), f"{scenario}/{label}: wrong refusal revision")
        for label in ("open", "close"):
            for sid in ("lost-alice", "lost-bob"):
                self.offer("lost_reply", label, sid)

    def offer_evidence(self):
        # These workers and the loopback client share the host monotonic clock.
        # Count operations per physical delivery, including both sides of a retry.
        replay_labels = {"bob_track_replay", "alice_replay", "alice_open_replay", "alice_close_replay",
                         "race_second", "initial_replay"}
        no_work = {"attempt_conflict", "aborted_attempt_conflict", "refused_correction", "refused_attempt_conflict"}
        rejected = no_work | {"aborted_correction", "aborted", "staged_old_owner"}
        ids = [r["request"].get("offer_id") for r in self.offers if isinstance(r.get("request"), dict)]
        self.check(all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(self.offers),
                   "offer IDs must be present and unique")
        self.check(set(self.events_by_offer) == set(ids), "worker events and client offers reference different offer IDs")
        for row in self.offers:
            req = row.get("request")
            if not isinstance(req, dict):
                continue
            label, op = row["label"], req.get("op")
            name = f"{row['scenario']}/{label}/{req.get('session_id')}"
            events = self.events_by_offer.get(req.get("offer_id"), [])
            counts = Counter(e["event"] for e in events)
            self.check(counts["rpc_received"] == 1 and events[0]["event"] == "rpc_received",
                       f"{name}: offer must start with exactly one worker arrival")
            self.check(all(e.get("session_id") == req.get("session_id") and e.get("attempt") == req.get("attempt")
                           and e.get("op", op) == op for e in events), f"{name}: worker event identity differs from request")
            self.check(all(e.get("op") == op for e in events if e["event"] == "rpc_received"),
                       f"{name}: arrival operation differs from request")
            start, end = row.get("start_monotonic_ns"), row.get("end_monotonic_ns")
            self.check(type(start) is int and type(end) is int and start < end and
                       all(type(e.get("monotonic_ns")) is int and start <= e["monotonic_ns"] <= end for e in events),
                       f"{name}: worker event outside client delivery interval")
            replay = label in replay_labels
            commits = op in {"open", "edit", "track", "close"} and not replay and label not in rejected
            ran = not replay and label not in no_work
            edit = ran and op == "edit"
            track = ran and op in {"track", "observe"}
            before_decoder = label == "aborted" or (label == "aborted_correction" and row["scenario"] == "failure_post_prompt")
            want = {"commit": int(commits), "replay": int(replay), "upstream_edit": int(edit),
                    "upstream_track_start": int(track), "upstream_track_end": int(track),
                    "decoder_call": int((edit and not before_decoder) or track),
                    "logits": int(edit and not before_decoder) + 2 * int(track),
                    "transport_drop_after_commit": int(label == "alice_correction_dropped")}
            for kind, count in want.items():
                self.check(counts[kind] == count, f"{name}: {kind} count {counts[kind]} != {count}")
            for event in events:
                if event["event"] == "logits":
                    phase = "tracked_frame_0" if track else "edit_1_preview"
                    episode = "bob_single" if req["session_id"] == "lost-bob" else "alice_single"
                    reference = self.oracle["references"][episode][phase]
                    self.check(event.get("dtype") == "torch." + reference["logit_dtype"] and
                               event.get("shape") == reference["shape"], f"{name}: wrong FP32 logit representation")
                    self.check(event.get("logit_source_device") == self.ready["device"], f"{name}: wrong logit source device")
                    nbytes = reference["logit_bytes"] if self.ready["device"].startswith("cuda") else 0
                    self.check(event.get("harness_logit_d2h_bytes") == nbytes, f"{name}: wrong harness logit transfer size")
                    if label in {"aborted_correction", "staged_old_owner"}:
                        expected = self.oracle["references"]["alice_single"]["edit_2_preview"]
                        self.check(event.get("frame") == 0 and event.get("object_id") == 2 and
                                   event.get("logit_sha256") == expected["logit_sha256"] and
                                   event.get("mask_sha256") == expected["mask_sha256"],
                                   f"{name}: staged candidate differs from isolated correction")
                if event["event"] in {"commit", "replay", "transport_drop_after_commit"}:
                    revision = req["base_revision"] + int(op in {"edit", "track"})
                    self.check(event.get("revision") == revision, f"{name}: wrong {event['event']} revision")

    def ordered(self, scenario, steps):
        seq = []
        for label, kind in steps:
            offer = self.offer(scenario, label)
            if offer:
                matched = self.event(kind, offer_id=offer["request"]["offer_id"])
                if self.check(len(matched) == 1, f"{scenario}/{label}: expected one {kind} for event ordering"):
                    seq.append(matched[0]["sequence"])
        self.check(len(seq) == len(steps) and all(a < b for a, b in zip(seq, seq[1:])),
                   f"{scenario}: incorrect event order {steps}")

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
        self.ordered(s, [("alice_correction_dropped", "rpc_received"), ("alice_correction_dropped", "upstream_edit"),
                         ("alice_correction_dropped", "decoder_call"), ("alice_correction_dropped", "logits"),
                         ("alice_correction_dropped", "commit"), ("alice_correction_dropped", "transport_drop_after_commit"),
                         ("bob_edit", "rpc_received"), ("bob_edit", "commit"), ("bob_track", "rpc_received"),
                         ("bob_track", "commit"), ("bob_track_replay", "replay"), ("alice_replay", "rpc_received"),
                         ("alice_replay", "replay")])

    def failure(self, stage):
        scenario, session = f"failure_{stage}", f"failure-{stage}"
        get = lambda label: self.offer(scenario, label)
        self.mask(get("initial"), "alice_initial_only", "edit_1_preview", 0, 2, 1)
        aborted, conflict = get("aborted_correction"), get("aborted_attempt_conflict")
        self.delivered(aborted, status="error", code="execution_aborted")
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
        gate_order = [("aborted_correction", "upstream_edit")]
        if stage == "candidate":
            gate_order.extend([("aborted_correction", "decoder_call"), ("aborted_correction", "logits")])
        self.ordered(scenario, [*gate_order, ("aborted_correction", "fault_reached"), ("aborted_correction", "abort"),
                                ("old_state", "rpc_received"), ("fresh_correction", "commit")])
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
        self.ordered(s, [("race_first", "logits"), ("race_first", "fault_reached"), ("race_second", "rpc_received"),
                         ("race_first", "fault_released"), ("race_first", "commit"), ("race_second", "replay")])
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
        self.ordered(s, [("staged_old_owner", "logits"), ("staged_old_owner", "fault_reached"),
                         ("revoke", "authority_revoked"), ("staged_old_owner", "fault_released"),
                         ("new_owner_old_state", "rpc_received"), ("new_owner_correction", "commit")])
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
        self.delivered(aborted, status="error", code="execution_aborted")
        self.same_attempt(aborted, retried)
        self.mask(retried, "alice_single", "edit_2_preview", 0, 2, 2)
        self.mask_track(get("retry_track"), "alice_single", 3)
        self.ordered(s, [("aborted", "upstream_edit"), ("aborted", "fault_reached"), ("aborted", "abort"),
                         ("same_attempt_retry", "rpc_received"), ("same_attempt_retry", "decoder_call"),
                         ("same_attempt_retry", "commit")])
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

    def bob_gpu(self):
        fields = ("allocated_before_bytes", "allocated_after_bytes", "peak_allocated_bytes", "peak_reserved_bytes")
        offers = [self.offer("lost_reply", "open", "lost-bob"), self.offer("lost_reply", "bob_edit"),
                  self.offer("lost_reply", "bob_track"), self.offer("lost_reply", "bob_track_replay")]
        measured = set()
        for offer in offers:
            if not offer:
                continue
            label = offer["label"]
            req = offer["request"]
            events = self.events_by_offer.get(req["offer_id"], [])
            allocations = [e for e in events if e["event"] == "bob_gpu_allocation"]
            if label == "bob_track_replay" and not allocations:
                continue
            if not self.check(len(allocations) == 1, f"{label}: missing or duplicate offer-scoped Bob GPU allocation"):
                continue
            alloc = allocations[0]
            measured.add(alloc["sequence"])
            self.check(alloc.get("device") == self.ready["device"], f"{label}: wrong GPU allocation device")
            if self.check(all(type(alloc.get(k)) is int and alloc[k] >= 0 for k in fields),
                          f"{label}: invalid GPU allocation fields"):
                before, after, peak, reserved = (alloc[k] for k in fields)
                self.check(0 < peak <= reserved and peak >= max(before, after), f"{label}: invalid GPU allocation peak")
                if label != "bob_track_replay":
                    self.check(peak > before, f"{label}: no new live GPU allocation during Bob execution")
            finish = "replay" if label == "bob_track_replay" else "commit"
            self.check(any(e["event"] == finish and e["sequence"] < alloc["sequence"] for e in events),
                       f"{label}: allocation sample precedes completion of Bob's operation")
        self.check(measured == {e["sequence"] for e in self.event("bob_gpu_allocation")},
                   "GPU allocation samples are not attributable to Bob's measured offers")

    def run(self):
        self.check(self.ready.get("arm") == self.trial.rsplit("-", 1)[0], "ready record identifies the wrong worker arm")
        self.required()
        self.offer_evidence()
        self.lost_reply()
        self.failure("post_prompt")
        self.failure("candidate")
        self.race()
        self.aborted_identical_retry()
        self.stale_owner()
        self.budget()
        self.reject_controls()
        if self.trial.startswith("djinn-"):
            for label in ("alice_correction_dropped", "alice_replay"):
                offer = self.offer("lost_reply", label)
                if offer:
                    offer_id = offer["request"]["offer_id"]
                    self.count("request_hold", "lost-alice", "correction", 1, offer_id=offer_id)
                    self.count("copy", "lost-alice", "correction", 1, offer_id=offer_id, stage="dispatch_request_frame")
            commits = self.event("commit", "lost-alice", "correction", revision=2)
            if len(commits) == 1:
                accounting = commits[0].get("resource_receipt", {})
                self.check(accounting.get("complete_tensor_accounting") is True,
                           "Djinn did not publish a fully accounted continuation")
        if self.ready["device"].startswith("cuda"):
            self.bob_gpu()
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
