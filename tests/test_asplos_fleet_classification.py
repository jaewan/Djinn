from scripts.asplos_fleet_fanout import (
    _find_crash_signatures,
    _summarize_client_errors,
)


def test_typed_resource_rejection_is_not_an_untyped_client_error():
    reports = {
        "c00": {
            "errors": ["ResourceExhaustedError: capacity"],
            "error_records": [
                {
                    "type": "ResourceExhaustedError",
                    "code": "RESOURCE_EXHAUSTED",
                    "reason": "physical_hbm_reservation",
                }
            ],
        }
    }

    typed, reasons, untyped = _summarize_client_errors(reports)

    assert typed == 1
    assert reasons == {"physical_hbm_reservation"}
    assert untyped == 0


def test_expected_exception_traceback_is_not_a_process_crash_signature():
    text = """Traceback (most recent call last):
GpuReservationRejected: RESOURCE_EXHAUSTED
"""

    assert _find_crash_signatures(text) == {}


def test_cuda_and_process_fatal_signatures_remain_fail_closed():
    signatures = _find_crash_signatures(
        "device-side assert triggered\nFatal Python error\nSegmentation fault"
    )

    assert signatures == {
        "cuda_device_assert": 1,
        "segmentation_fault": 1,
        "fatal_python_error": 1,
    }
