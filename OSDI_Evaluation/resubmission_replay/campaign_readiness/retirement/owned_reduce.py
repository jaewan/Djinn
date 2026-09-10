"""Independent v2 receive-evidence reader; no Djinn decoder/producer import."""
import hashlib
from pathlib import Path
from .reduce import decode_wire, digest, read, require


def owned_wire_loader(root, report):
    root = Path(root).resolve()
    receipts = read(root / "owned_response_capture.json")
    require(receipts["schema"] == "r9ak-owned-wire-capture/2"
            and receipts["pending_responses"] == 0 and receipts["failed_requests"] == 0
            and receipts["adapters_restored"] is True and receipts["failure"] is None
            and receipts["hash_during_receive"] is True
            and receipts["responses"] == [r["complete_decoded_response"]["owned_wire_receipt"] for r in report["requests"]]
            and len(receipts["responses"]) > 0
            and len({r["file"] for r in receipts["responses"]}) == len(receipts["responses"]),
            "owned receive evidence incomplete, duplicate or unqualified")

    def load(row, identity):
        receipt = row["complete_decoded_response"]["owned_wire_receipt"]
        path = root / receipt["file"]
        require(not Path(receipt["file"]).is_absolute() and path.resolve().is_relative_to(root)
                and path.is_file() and path.stat().st_size == receipt["bytes"]
                and digest(path) == receipt["sha256"] and receipt["message_type"] == 6
                and row["service_cycle_end_ns"] <= receipt["start_ns"] < receipt["end_ns"]
                <= row["after"]["monotonic_ns"], "owned body identity or post-close window differs")
        h = hashlib.sha256(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        require(h.hexdigest() == receipt["received_frame_sha256"], "received frame digest differs")
        return decode_wire(path, identity)
    return load, receipts
