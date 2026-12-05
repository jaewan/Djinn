"""Conditional activation budgets for the provisional one-resident-generation design."""
import json
from pathlib import Path

OPTIMALITY = Path(__file__).resolve().parent.parent
DEADLINE_MS = 1500
GUARD_MS = 50
WEIGHT_BYTES = 155_851_016


def slower_client_ms(receipt):
    return max(next(r["finish_ms"] for r in client["replies"] if r["op"] == "track")
               - receipt["releases_ms"][user] for user, client in receipt["users"].items())


def main():
    traces = OPTIMALITY / "service" / "delivery"
    copies = json.loads((OPTIMALITY/"bandwidth.json").read_text())
    one_upload = WEIGHT_BYTES / copies["bytes"] * copies["pinned"]["h2d"]["median_ms"]
    one_download = WEIGHT_BYTES / copies["bytes"] * copies["pinned"]["d2h"]["median_ms"]
    print(f"Weight copy estimates in ms. Upload {one_upload:.2f}, download {one_download:.2f}, "
          f"serial round trip {one_upload + one_download:.2f}")
    for phase, switches in (("resuming", 1), ("short_idle", 2), ("long_idle", 2)):
        pattern = f"{phase}-1050-*-edf_prepared.json"
        samples = [slower_client_ms(json.loads(p.read_text())) for p in sorted(traces.glob(pattern))]
        if len(samples) != 2:
            raise ValueError(f"expected two matched blocks for {phase}")
        slack = DEADLINE_MS - max(samples)
        upload_floor = switches * one_upload
        print(f"{phase}: residual {slack:.1f} ms, up to {switches} uploads, "
              f"copy estimate {upload_floor:.1f} ms, "
              f"budget after 50 ms guard and bulk copies {slack - GUARD_MS - upload_floor:.1f} ms")


if __name__ == "__main__":
    main()
