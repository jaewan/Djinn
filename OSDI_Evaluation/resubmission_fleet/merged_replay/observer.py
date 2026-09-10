"""Owning response observer for a new fleet replay, never the frozen R9-Y gate."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement.owned_capture import ReceiveCapture

SCHEMA = "merged-fleet-owned-decoded/1"


class DecodedCapture:
    def __init__(self, out, journal):
        self.out, self.journal = Path(out), journal
        self.active_label = None
        self.records = []

    @contextmanager
    def installed(self):
        from djinn.wire import owned_response as wire
        # Match the inherited fleet client's module instance and its selected
        # durable/buffered sink. Do not import a second copy by another name.
        import public_smoke as smoke
        capture = ReceiveCapture()
        with capture.install():
            original = wire.request_owned_model

            async def observed(*args, **kwargs):
                label = self.active_label
                if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", label):
                    raise RuntimeError("owning response has no safe offered label")
                if any(row["label"] == label for row in self.records):
                    raise RuntimeError("duplicate response label")
                kind, response = await original(*args, **kwargs)
                if self.active_label != label or kind != 6:
                    raise RuntimeError("response offer identity changed")
                owner, views = capture.pending[id(response)]
                if owner is not response:
                    raise RuntimeError("receive owner differs")
                size = sum(v.nbytes for v in views)
                plain = hashlib.sha256()
                framed = hashlib.sha256(size.to_bytes(8, "big"))
                for view in views:
                    plain.update(view)
                    framed.update(view)
                if size != response.wire_body_bytes or framed.hexdigest() != response.frame_sha256:
                    raise RuntimeError("received body changed before snapshot")
                decoded = response.result, response.metrics, response.status, response.message
                name = f"{label}-decoded-{len(self.records):02d}.pt"
                smoke.save_tensor_tree(self.out / name, decoded)
                record = dict(label=label, file=name, wire_bytes=size, wire_sha256=plain.hexdigest(),
                    status=response.status, message=response.message,
                    kv_scan_complete=True, kv_hits=smoke.kv_hits(decoded),
                    observer_schema=SCHEMA, received_frame_sha256=response.frame_sha256,
                    receive_hashing=True)
                self.records.append(record)
                self.journal.emit("decoded_response_saved", record=record)
                del capture.pending[id(response)]
                return kind, response

            with patch.object(wire, "request_owned_model", observed):
                yield self
                if capture.pending or capture.active_request or capture.failed_requests:
                    raise RuntimeError("incomplete owning receive evidence")
