from collections import Counter

YAHTZEE_SCORE = 50
SMALL_STRAIGHT_SCORE = 15
LARGE_STRAIGHT_SCORE = 20
SMALL_STRAIGHT = frozenset({1, 2, 3, 4, 5})
LARGE_STRAIGHT = frozenset({2, 3, 4, 5, 6})


class Yahtzee:
    @staticmethod
    def _sum_matching(dice, target):
        return sum(die for die in dice if die == target)

    @staticmethod
    def _count_dice(dice):
        return Counter(dice)

    @staticmethod
    def chance(d1, d2, d3, d4, d5):
        return sum((d1, d2, d3, d4, d5))

    @staticmethod
    def yahtzee(dice):
        return YAHTZEE_SCORE if 5 in Yahtzee._count_dice(dice).values() else 0

    @staticmethod
    def ones(d1, d2, d3, d4, d5):
        return Yahtzee._sum_matching((d1, d2, d3, d4, d5), 1)

    @staticmethod
    def twos(d1, d2, d3, d4, d5):
        return Yahtzee._sum_matching((d1, d2, d3, d4, d5), 2)

    @staticmethod
    def threes(d1, d2, d3, d4, d5):
        return Yahtzee._sum_matching((d1, d2, d3, d4, d5), 3)

    def __init__(self, d1, d2, d3, d4, d5):
        self.dice = [d1, d2, d3, d4, d5]

    def fours(self):
        return self._sum_matching(self.dice, 4)

    def fives(self):
        return self._sum_matching(self.dice, 5)

    def sixes(self):
        return self._sum_matching(self.dice, 6)

    @staticmethod
    def score_pair(d1, d2, d3, d4, d5):
        counts = Yahtzee._count_dice((d1, d2, d3, d4, d5))
        pairs = [value for value, count in counts.items() if count == 2]
        return max(pairs) * 2 if pairs else 0

    @staticmethod
    def two_pair(d1, d2, d3, d4, d5):
        counts = Yahtzee._count_dice((d1, d2, d3, d4, d5))
        pairs = [value for value, count in counts.items() if count == 2]
        return sum(pairs) * 2 if len(pairs) == 2 else 0

    @staticmethod
    def four_of_a_kind(d1, d2, d3, d4, d5):
        counts = Yahtzee._count_dice((d1, d2, d3, d4, d5))
        for value, count in counts.items():
            if count == 4:
                return value * 4
        return 0

    @staticmethod
    def three_of_a_kind(d1, d2, d3, d4, d5):
        counts = Yahtzee._count_dice((d1, d2, d3, d4, d5))
        for value, count in counts.items():
            if count == 3:
                return value * 3
        return 0

    @staticmethod
    def smallStraight(d1, d2, d3, d4, d5):
        return (
            SMALL_STRAIGHT_SCORE
            if frozenset((d1, d2, d3, d4, d5)) == SMALL_STRAIGHT
            else 0
        )

    @staticmethod
    def largeStraight(d1, d2, d3, d4, d5):
        return (
            LARGE_STRAIGHT_SCORE
            if frozenset((d1, d2, d3, d4, d5)) == LARGE_STRAIGHT
            else 0
        )

    @staticmethod
    def fullHouse(d1, d2, d3, d4, d5):
        counts = Yahtzee._count_dice((d1, d2, d3, d4, d5))
        pair = [value for value, count in counts.items() if count == 2]
        triple = [value for value, count in counts.items() if count == 3]
        if pair and triple:
            return pair[0] * 2 + triple[0] * 3
        return 0
