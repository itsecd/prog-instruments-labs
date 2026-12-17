from variant28 import Report, valid
from checksum import calculate_checksum

EXAMPLE = dict(
    telephone="+7-(999)-215-40-19",
    height="1.77",
    snils="26197937625",
    identifier="16-69/37",
    occupation="Web-программист",
    longitude="56.229813",
    blood_type="O−",
    issn="8959-2991",
    locale_code="zh-tw",
    date="2001-03-25",
)


def test_all_formats():
    assert all(valid(key, value) for key, value in EXAMPLE.items())
    assert all(not valid(key, value + "_") for key, value in EXAMPLE.items())


def test_longitude_limits():
    for value in ("180", "-180.0", "0", "179.999"):
        assert valid("longitude", value)
    for value in ("180.1", "-181", "12°"):
        assert not valid("longitude", value)


def test_calendar():
    assert valid("date", "2024-02-29")
    assert not valid("date", "2023-02-29")


def test_one_index_per_record():
    report = Report()
    report.check(dict(EXAMPLE, height="1,77", snils=""))
    report.check(EXAMPLE)
    report.check(dict(EXAMPLE, identifier="invalid"))
    assert report.errors == {0: ["height", "snils"], 2: ["identifier"]}
    assert report.checksum() == calculate_checksum([0, 2])
