
from unittest.mock import patch

from lab_5 import service
from lab_5.legacy_monitor import LegacyResult, LegacyTarget


def fake_result(ok):
    return LegacyResult(
        name="Test",
        url="https://test.example/",
        status_code=200 if ok else None,
        elapsed_ms=10.0,
        ok=ok,
        error=None if ok else "Connection error",
    )


def test_status_change_is_detected():
    service._PREVIOUS_STATUS.clear()

    target = LegacyTarget(
        name="Test",
        url="https://test.example/",
    )

    with patch.object(
        service, "perform_request",
        side_effect=[fake_result(True), fake_result(False)]
    ):
        service.checked_results([target])
        service.checked_results([target])

    assert service._PREVIOUS_STATUS[target.url] is False
