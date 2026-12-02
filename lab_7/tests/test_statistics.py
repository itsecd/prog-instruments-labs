from tennis_stats.baseline import count_wins_slow
from tennis_stats.optimized import count_wins_fast


def test_empty_matches():
    assert count_wins_slow([]) == {}
    assert count_wins_fast([]) == {}


def test_simple_matches():
    matches = [
        ("Anna", "Maria", "Anna"),
        ("Anna", "Olga", "Olga"),
        ("Maria", "Olga", "Anna"),
    ]
    expected = {"Anna": 2, "Maria": 0, "Olga": 1}
    assert count_wins_slow(matches) == expected
    assert count_wins_fast(matches) == expected


def test_player_without_wins_is_in_result():
    assert count_wins_fast([("Anna", "Maria", "Anna")]) == {"Anna": 1, "Maria": 0}


def test_versions_match():
    matches = [("A", "B", "A"), ("C", "A", "C"), ("B", "C", "B")]
    assert count_wins_slow(matches) == count_wins_fast(matches)
