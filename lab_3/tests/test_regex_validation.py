from lab_3.validate_catalog import PATTERNS, validate_csv, validate_row
from lab_3.extract_links import extract_links


def valid_record():
    return {
        "email": "alex@example.org",
        "telephone": "+7-(999)-123-45-67",
        "http_status": "200 OK",
        "height": "1.82",
        "snils": "12345678901",
        "inn": "123456789012",
        "passport": "45 09 123456",
        "ipv4": "192.168.1.1",
        "hex_color": "#aabbcc",
        "uuid": "550e8400-e29b-41d4-a716-446655440000",
    }


def test_ten_patterns_are_configured():
    assert len(PATTERNS) == 10


def test_valid_record_has_no_issues():
    assert validate_row(2, valid_record()) == []


def test_invalid_record_reports_fields():
    row = valid_record()
    row["ipv4"] = "999.1.1.1"
    row["email"] = "broken"
    issues = validate_row(3, row)
    assert {issue.field for issue in issues} == {"ipv4", "email"}


def test_ipv4_octet_boundaries():
    assert PATTERNS["ipv4"].fullmatch("255.0.10.1")
    assert not PATTERNS["ipv4"].fullmatch("256.0.10.1")


def test_catalog_fixture_contains_invalid_cells():
    issues = validate_csv("lab_3/data/targets.csv")
    assert len(issues) > 0


def test_extract_links_supports_three_quote_styles():
    html = '<a href="one">a</a><a href=\'two\'>b</a><a href=three>c</a>'
    assert extract_links(html) == ["one", "two", "three"]
