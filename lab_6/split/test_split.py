import pytest

from . import split as app


@pytest.mark.parametrize("paid", [-1, False, "", None, "2.5"])
def test_invalid_amount(paid):
    with pytest.raises(ValueError):
        app.balances([dict(name="A", paid=paid)])


@pytest.mark.parametrize("total", range(12))
def test_rounding(total):
    rows = [dict(name=k, paid=total if k == "A" else 0) for k in "ABC"]
    net = app.balances(rows)
    assert sum(net.values()) == 0
    assert net["A"] == total - (total + 2) // 3


def test_empty():
    assert app.analyze([]) == []


def test_duplicate():
    assert app.balances([dict(name="A", paid=1)] * 2 + [dict(name="B", paid=0)]) == {
        "A": 1,
        "B": -1,
    }


def test_multiple_creditors():
    rows = [dict(name=k, paid=v) for k, v in zip("ABC", [3, 3, 0])]
    assert app.analyze(rows) == [dict(sender="C", receiver=k, amount=1) for k in "BA"]


def test_equal():
    assert app.analyze([dict(name=k, paid=1) for k in "AB"]) == []


def test_report(tmp_path):
    path = tmp_path / "report.json"
    assert app.main(["-o", str(path)]) == 0
    assert app.read_rows(path) == app.analyze(app.EXAMPLE)
    assert app.main(["-o", str(path)]) == 2


def test_csv(tmp_path):
    path = tmp_path / "in.csv"
    app.save_report(path, app.EXAMPLE)
    assert app.analyze(app.read_rows(path)) == app.analyze(app.EXAMPLE)


def test_filter():
    assert app.select(app.EXAMPLE, "АННА", 1) == app.EXAMPLE[:1]


def test_bad_limit():
    with pytest.raises(ValueError):
        app.select([], "", 0)
