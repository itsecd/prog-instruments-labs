"""Small offline checks for the variant 31 validation rules."""

import pytest
from validator import FIELD_PATTERNS


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("email", "first.last42@sub.example.ru"),
        ("height", "1.76"),
        ("inn", "733499833600"),
        ("passport", "27 17 117724"),
        ("occupation", "Web-программист"),
        ("latitude", "-8.287791"),
        ("hex_color", "#d8346b"),
        ("issn", "1931-0891"),
        ("uuid", "3a7fb1ca-bdc6-4314-ad9a-6370f7a9657b"),
        ("time", "18:24:12.734883"),
    ],
)
def test_examples_match_their_field_pattern(field: str, value: str) -> None:
    assert FIELD_PATTERNS[field].fullmatch(value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("email", "name@@example.com"),
        ("height", "10.00"),
        ("inn", "12345678901"),
        ("passport", "2717117724"),
        ("occupation", "Менеджер!"),
        ("latitude", "91.000000"),
        ("hex_color", "#abc12"),
        ("issn", "1931-089"),
        ("uuid", "not-a-uuid"),
        ("time", "24:00:00.000000"),
    ],
)
def test_obviously_invalid_values_do_not_match(field: str, value: str) -> None:
    assert FIELD_PATTERNS[field].fullmatch(value) is None


def test_exactly_ten_patterns_are_defined() -> None:
    assert len(FIELD_PATTERNS) == 10
