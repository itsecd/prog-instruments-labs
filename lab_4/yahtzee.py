from collections import Counter
from collections.abc import Sequence


class Yahtzee:
    """Подсчёт очков по правилам игры Yahtzee."""

    @staticmethod
    def _validate_dice(dice: Sequence[int]) -> None:
        """Проверяет, что передано ровно 5 костей со значениями 1..6."""
        if len(dice) != 5:
            raise ValueError("Expected exactly 5 dice")
        if any(die < 1 or die > 6 for die in dice):
            raise ValueError("Dice values must be between 1 and 6")

    @staticmethod
    def _counts(dice: Sequence[int]) -> Counter[int]:
        """Возвращает счётчик выпавших граней."""
        Yahtzee._validate_dice(dice)
        return Counter(dice)

    @staticmethod
    def _score_number(dice: Sequence[int], number: int) -> int:
        """Сумма очков за все выпавшие кости с указанным значением."""
        Yahtzee._validate_dice(dice)
        return number * dice.count(number)

    @staticmethod
    def chance(dice: Sequence[int]) -> int:
        """Сумма всех костей."""
        Yahtzee._validate_dice(dice)
        return sum(dice)

    @staticmethod
    def yahtzee(dice: Sequence[int]) -> int:
        """50 очков за пять одинаковых костей."""
        counts = Yahtzee._counts(dice)
        return 50 if 5 in counts.values() else 0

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
        """Очки за пару: старшая пара * 2."""
        counts = Yahtzee._counts(dice)
        for face in range(6, 0, -1):
            if counts[face] == 2:
                return face * 2
        return 0

    @staticmethod
    def two_pair(dice: Sequence[int]) -> int:
        """Очки за две пары: сумма граней обеих пар * 2."""
        counts = Yahtzee._counts(dice)
        pairs = [face for face in range(6, 0, -1) if counts[face] == 2]
        return sum(pairs) * 2 if len(pairs) == 2 else 0

    @staticmethod
    def three_of_a_kind(dice: Sequence[int]) -> int:
        """Очки за три одинаковые кости: грань * 3."""
        counts = Yahtzee._counts(dice)
        for face in range(1, 7):
            if counts[face] == 3:
                return face * 3
        return 0

    @staticmethod
    def four_of_a_kind(dice: Sequence[int]) -> int:
        """Очки за четыре одинаковые кости: грань * 4."""
        counts = Yahtzee._counts(dice)
        for face in range(1, 7):
            if counts[face] == 4:
                return face * 4
        return 0

    @staticmethod
    def small_straight(dice: Sequence[int]) -> int:
        """15 очков за малый стрит 1-2-3-4-5."""
        counts = Yahtzee._counts(dice)
        return 15 if all(counts[face] == 1 for face in range(1, 6)) else 0

    @staticmethod
    def large_straight(dice: Sequence[int]) -> int:
        """20 очков за большой стрит 2-3-4-5-6."""
        counts = Yahtzee._counts(dice)
        return 20 if all(counts[face] == 1 for face in range(2, 7)) else 0

    @staticmethod
    def full_house(dice: Sequence[int]) -> int:
        """Очки за фулл-хаус: пара * 2 + тройка * 3."""
        counts = Yahtzee._counts(dice)
        pairs = [face for face, amount in counts.items() if amount == 2]
        threes = [face for face, amount in counts.items() if amount == 3]
        if len(pairs) == 1 and len(threes) == 1:
            return pairs[0] * 2 + threes[0] * 3
        return 0