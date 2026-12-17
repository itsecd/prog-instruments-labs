from pipeline import baseline_filter, optimized_filter


def test_implementations_have_same_result():
    rows = [("a", "x"), ("b", "y"), ("c", "x")]
    assert (
        baseline_filter(rows, ["x"])
        == optimized_filter(rows, ["x"])
        == [("a", "x"), ("c", "x")]
    )


def test_empty_allowed():
    assert optimized_filter([("a", "x")], []) == []
