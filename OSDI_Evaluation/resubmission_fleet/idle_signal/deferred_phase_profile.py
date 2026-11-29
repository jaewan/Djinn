"""Separately versioned deferred-copy-evidence profile; runtime unchanged."""
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from OSDI_Evaluation.resubmission_fleet.idle_signal import phase_profile as profile
from OSDI_Evaluation.resubmission_fleet.idle_signal.deferred_marks import DeferredMarks, LIMIT_BYTES, LIMIT_MARKS


def main():
    original_write = profile.entry.write_json
    def write(path, value):
        if Path(path).name == 'scope.json':
            value = dict(value, copy_evidence='deferred-copy-marks/1',
                copy_evidence_byte_limit=LIMIT_BYTES, copy_evidence_mark_limit=LIMIT_MARKS)
        return original_write(path, value)
    with patch.object(profile, '__file__', str(Path(__file__).resolve())), \
         patch.object(profile.entry, 'write_json', write):
        if len(sys.argv) < 2 or sys.argv[1] != 'worker':
            return profile.main()
        out = Path(sys.argv[sys.argv.index('--out') + 1])
        sink = DeferredMarks(out)
        # The observer is active for the whole worker, but only copy marks are
        # deferred. Flush after body/cleanup; any failure propagates to parent.
        with sink.install():
            result = profile.main()
        original_write(out / 'deferred_copy_receipt.json', sink.flush())
        return result


if __name__ == '__main__':
    raise SystemExit(main())
