import pytest

from yahtzee import Yahtzee


def test_chance_scores_sum_of_all_dice():
    assert Yahtzee.chance([2, 3, 4, 5, 1]) == 15
    assert Yahtzee.chance([3, 3, 4, 5, 1]) == 16


def test_yahtzee_scores_50():
    assert Yahtzee.yahtzee([4, 4, 4, 4, 4]) == 50
    assert Yahtzee.yahtzee([6, 6, 6, 6, 6]) == 50
    assert Yahtzee.yahtzee([6, 6, 6, 6, 3]) == 0


def test_1s():
    assert Yahtzee.ones([1, 2, 3, 4, 5]) == 1
    assert Yahtzee.ones([1, 2, 1, 4, 5]) == 2
    assert Yahtzee.ones([6, 2, 2, 4, 5]) == 0
    assert Yahtzee.ones([1, 2, 1, 1, 1]) == 4


def test_2s():
    assert Yahtzee.twos([1, 2, 3, 2, 6]) == 4
    assert Yahtzee.twos([2, 2, 2, 2, 2]) == 10


def test_threes():
    assert Yahtzee.threes([1, 2, 3, 2, 3]) == 6
    assert Yahtzee.threes([2, 3, 3, 3, 3]) == 12


def test_fours():
    assert Yahtzee.fours([4, 4, 4, 5, 5]) == 12
    assert Yahtzee.fours([4, 4, 5, 5, 5]) == 8
    assert Yahtzee.fours([4, 5, 5, 5, 5]) == 4


def test_fives():
    assert Yahtzee.fives([4, 4, 4, 5, 5]) == 10
    assert Yahtzee.fives([4, 4, 5, 5, 5]) == 15
    assert Yahtzee.fives([4, 5, 5, 5, 5]) == 20


def test_sixes():
    assert Yahtzee.sixes([4, 4, 4, 5, 5]) == 0
    assert Yahtzee.sixes([4, 4, 6, 5, 5]) == 6
    assert Yahtzee.sixes([6, 5, 6, 6, 5]) == 18


def test_one_pair():
    assert Yahtzee.score_pair([3, 4, 3, 5, 6]) == 6
    assert Yahtzee.score_pair([5, 3, 3, 3, 5]) == 10
    assert Yahtzee.score_pair([5, 3, 6, 6, 5]) == 12


def test_two_pair():
    assert Yahtzee.two_pair([3, 3, 5, 4, 5]) == 16
    assert Yahtzee.two_pair([3, 3, 5, 5, 5]) == 0


def test_three_of_a_kind():
    assert Yahtzee.three_of_a_kind([3, 3, 3, 4, 5]) == 9
    assert Yahtzee.three_of_a_kind([5, 3, 5, 4, 5]) == 15
    assert Yahtzee.three_of_a_kind([3, 3, 3, 3, 5]) == 0


def test_four_of_a_kind():
    assert Yahtzee.four_of_a_kind([3, 3, 3, 3, 5]) == 12
    assert Yahtzee.four_of_a_kind([5, 5, 5, 4, 5]) == 20
    # исправленная строка из исходного теста:
    assert Yahtzee.four_of_a_kind([3, 3, 3, 3, 3]) == 0


def test_small_straight():
    assert Yahtzee.small_straight([1, 2, 3, 4, 5]) == 15
    assert Yahtzee.small_straight([2, 3, 4, 5, 1]) == 15
    assert Yahtzee.small_straight([1, 2, 2, 4, 5]) == 0


def test_large_straight():
    assert Yahtzee.large_straight([6, 2, 3, 4, 5]) == 20
    assert Yahtzee.large_straight([2, 3, 4, 5, 6]) == 20
    assert Yahtzee.large_straight([1, 2, 2, 4, 5]) == 0


def test_full_house():
    assert Yahtzee.full_house([6, 2, 2, 2, 6]) == 18
    assert Yahtzee.full_house([2, 3, 4, 5, 6]) == 0