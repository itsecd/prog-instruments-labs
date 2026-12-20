"""Refactored Yahtzee scoring rules kata."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

YAHTZEE_SCORE = 50
SMALL_STRAIGHT_SCORE = 15
LARGE_STRAIGHT_SCORE = 20
SMALL_STRAIGHT = frozenset({1, 2, 3, 4, 5})
LARGE_STRAIGHT = frozenset({2, 3, 4, 5, 6})


class Yahtzee:
    """Calculates scores for classic Yahtzee dice combinations."""

    def __init__(self, d1: int, d2: int, d3: int, d4: int, d5: int) -> None:
        self.dice: tuple[int, ...] = (d1, d2, d3, d4, d5)

    @staticmethod
    def _sum_matching(dice: Iterable[int], target: int) -> int:
        return sum(die for die in dice if die == target)

    @staticmethod
    def _score_exact_count(dice: Iterable[int], required_count: int) -> int:
        counts = Counter(dice)
        for value, count in counts.items():
            if count == required_count:
                return value * required_count
        return 0

    @staticmethod
    def chance(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Sum of all five dice."""
        return sum((d1, d2, d3, d4, d5))

    @staticmethod
    def yahtzee(dice: Iterable[int]) -> int:
        """Score 50 when all five dice share the same value."""
        return YAHTZEE_SCORE if 5 in Counter(dice).values() else 0

    @staticmethod
    def ones(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Sum of all ones."""
        return Yahtzee._sum_matching((d1, d2, d3, d4, d5), 1)

    @staticmethod
    def twos(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Sum of all twos."""
        return Yahtzee._sum_matching((d1, d2, d3, d4, d5), 2)

    @staticmethod
    def threes(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Sum of all threes."""
        return Yahtzee._sum_matching((d1, d2, d3, d4, d5), 3)

    def fours(self) -> int:
        """Sum of all fours."""
        return self._sum_matching(self.dice, 4)

    def fives(self) -> int:
        """Sum of all fives."""
        return self._sum_matching(self.dice, 5)

    def sixes(self) -> int:
        """Sum of all sixes."""
        return self._sum_matching(self.dice, 6)

    @staticmethod
    def score_pair(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Score of the highest exact pair."""
        pairs = [
            value for value, count in Counter((d1, d2, d3, d4, d5)).items() if count == 2
        ]
        return max(pairs) * 2 if pairs else 0

    @staticmethod
    def two_pair(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Combined score of exactly two distinct pairs."""
        pairs = [
            value for value, count in Counter((d1, d2, d3, d4, d5)).items() if count == 2
        ]
        return sum(pairs) * 2 if len(pairs) == 2 else 0

    @staticmethod
    def four_of_a_kind(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Score of four identical dice."""
        return Yahtzee._score_exact_count((d1, d2, d3, d4, d5), 4)

    @staticmethod
    def three_of_a_kind(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Score of three identical dice."""
        return Yahtzee._score_exact_count((d1, d2, d3, d4, d5), 3)

    @staticmethod
    def small_straight(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Score 15 for the straight 1-2-3-4-5."""
        return (
            SMALL_STRAIGHT_SCORE
            if frozenset((d1, d2, d3, d4, d5)) == SMALL_STRAIGHT
            else 0
        )

    @staticmethod
    def large_straight(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Score 20 for the straight 2-3-4-5-6."""
        return (
            LARGE_STRAIGHT_SCORE
            if frozenset((d1, d2, d3, d4, d5)) == LARGE_STRAIGHT
            else 0
        )

    @staticmethod
    def full_house(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:
        """Sum of all dice when the roll forms a pair and a triple."""
        counts = Counter((d1, d2, d3, d4, d5))
        pair = [value for value, count in counts.items() if count == 2]
        triple = [value for value, count in counts.items() if count == 3]
        return pair[0] * 2 + triple[0] * 3 if pair and triple else 0

    # Backwards-compatible aliases for original camelCase API.
    smallStraight = small_straight
    largeStraight = large_straight
    fullHouse = full_house
