from collections.abc import Sequence


class Yahtzee:
    @staticmethod
    def _tally(dice: Sequence[int]) -> list[int]:
        counts = [0] * 6
        for die in dice:
            counts[die - 1] += 1
        return counts

    @staticmethod
    def _score_number(dice: Sequence[int], number: int) -> int:
        return number * sum(1 for die in dice if die == number)

    @staticmethod
    def chance(dice: Sequence[int]) -> int:
        return sum(dice)

    @staticmethod
    def yahtzee(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        if 5 in counts:
            return 50
        return 0

    @staticmethod
    def ones(dice: Sequence[int]) -> int:
        return Yahtzee._score_number(dice, 1)

    @staticmethod
    def twos(dice: Sequence[int]) -> int:
        return Yahtzee._score_number(dice, 2)

    @staticmethod
    def threes(dice: Sequence[int]) -> int:
        return Yahtzee._score_number(dice, 3)

    @staticmethod
    def fours(dice: Sequence[int]) -> int:
        return Yahtzee._score_number(dice, 4)

    @staticmethod
    def fives(dice: Sequence[int]) -> int:
        return Yahtzee._score_number(dice, 5)

    @staticmethod
    def sixes(dice: Sequence[int]) -> int:
        return Yahtzee._score_number(dice, 6)

    @staticmethod
    def score_pair(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        for face in range(6, 0, -1):
            if counts[face - 1] == 2:
                return face * 2
        return 0

    @staticmethod
    def two_pair(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        pairs = [face for face in range(6, 0, -1) if counts[face - 1] == 2]
        if len(pairs) == 2:
            return sum(pairs) * 2
        return 0

    @staticmethod
    def three_of_a_kind(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        for face in range(1, 7):
            if counts[face - 1] == 3:
                return face * 3
        return 0

    @staticmethod
    def four_of_a_kind(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        for face in range(1, 7):
            if counts[face - 1] == 4:
                return face * 4
        return 0

    @staticmethod
    def small_straight(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        if all(counts[face - 1] == 1 for face in range(1, 6)):
            return 15
        return 0

    @staticmethod
    def large_straight(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        if all(counts[face - 1] == 1 for face in range(2, 7)):
            return 20
        return 0

    @staticmethod
    def full_house(dice: Sequence[int]) -> int:
        counts = Yahtzee._tally(dice)
        pair_face = None
        three_face = None
        for face in range(1, 7):
            if counts[face - 1] == 2:
                pair_face = face
            elif counts[face - 1] == 3:
                three_face = face
        if pair_face is not None and three_face is not None:
            return pair_face * 2 + three_face * 3
        return 0