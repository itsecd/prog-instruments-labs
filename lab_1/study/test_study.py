from study import EXAMPLE, analyze


def test_capacity():
    report = analyze(EXAMPLE)
    assert sum(r["minutes"] for r in report if r["status"] == "дефицит") == 20
    assert report[0]["subject"] == "Физика"
