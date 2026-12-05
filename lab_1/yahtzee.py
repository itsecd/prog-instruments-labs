class Yahtzee:
    @staticmethod
    def chance(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        return d1 + d2 + d3 + d4 + d5

    @staticmethod
    def yahtzee(dice: list[int]) -> int:
        if len(dice) == 5 and len(set(dice)) == 1:
            return 50
        return 0

    @staticmethod
    def ones(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        return sum(1 for d in (d1, d2, d3, d4, d5) if d == 1)

    @staticmethod
    def twos(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        return sum(2 for d in (d1, d2, d3, d4, d5) if d == 2)

    @staticmethod
    def threes(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        return sum(3 for d in (d1, d2, d3, d4, d5) if d == 3)

    def __init__(self, d1: int, d2: int, d3: int, d4: int, d5: int) -> None:  # noqa: PLR0913
        self.dice = [d1, d2, d3, d4, d5]

    def fours(self) -> int:
        return sum(4 for d in self.dice if d == 4)

    def fives(self) -> int:
        return sum(5 for d in self.dice if d == 5)

    def sixes(self) -> int:
        return sum(6 for d in self.dice if d == 6)

    @staticmethod
    def score_pair(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        counts = [0] * 6
        for d in (d1, d2, d3, d4, d5):
            counts[d - 1] += 1
        for i in range(5, -1, -1):
            if counts[i] == 2:
                return (i + 1) * 2
        return 0

    @staticmethod
    def two_pair(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        counts = [0] * 6
        for d in (d1, d2, d3, d4, d5):
            counts[d - 1] += 1
        pairs = [i + 1 for i, count in enumerate(counts) if count == 2]
        if len(pairs) == 2:
            return sum(pairs) * 2
        return 0

    @staticmethod
    def four_of_a_kind(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        counts = [0] * 6
        for d in (d1, d2, d3, d4, d5):
            counts[d - 1] += 1
        for i, count in enumerate(counts):
            if count == 4:
                return (i + 1) * 4
        return 0

    @staticmethod
    def three_of_a_kind(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        counts = [0] * 6
        for d in (d1, d2, d3, d4, d5):
            counts[d - 1] += 1
        for i, count in enumerate(counts):
            if count == 3:
                return (i + 1) * 3
        return 0

    @staticmethod
    def small_straight(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        dice_set = {d1, d2, d3, d4, d5}
        if {1, 2, 3, 4, 5}.issubset(dice_set):
            return 15
        return 0

    @staticmethod
    def large_straight(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        dice_set = {d1, d2, d3, d4, d5}
        if {2, 3, 4, 5, 6}.issubset(dice_set):
            return 20
        return 0

    @staticmethod
    def full_house(d1: int, d2: int, d3: int, d4: int, d5: int) -> int:  # noqa: PLR0913
        counts = [0] * 6
        for d in (d1, d2, d3, d4, d5):
            counts[d - 1] += 1
        has_two = False
        has_three = False
        two_val = 0
        three_val = 0
        for i, count in enumerate(counts):
            if count == 2:
                has_two = True
                two_val = i + 1
            elif count == 3:
                has_three = True
                three_val = i + 1
        if has_two and has_three:
            return two_val * 2 + three_val * 3
        return 0
