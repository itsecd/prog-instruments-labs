"""Score calculation for the dice game Yatzy (implementation #2, match/case).

Laboratory work #5 "Logging": logging has been added to the original kata
implementation using the loguru library.

Two sinks are configured:
    1. Console (stderr) -- INFO level and above, short format.
    2. File yatzy.log   -- DEBUG level and above, rotation at 1 MB,
                           verbose format (time, level, module, function, line).
                           
"""

import sys
from enum import Enum
from pathlib import Path

from loguru import logger

logger.remove()

logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
)

logger.add(
    Path(__file__).resolve().parent / "yatzy.log",
    level="DEBUG",
    rotation="1 MB",
    retention="7 days",
    encoding="utf-8",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
)

logger.info("yatzy2 module loaded: console=INFO, file=yatzy.log (DEBUG, rotation 1 MB)")


class YatzyCategory(Enum):
    """Scoring categories available in the game of Yatzy."""

    CHANCE = 0
    YATZY = 1
    ONES = 2
    TWOS = 3
    THREES = 4
    FOURS = 5
    FIVES = 6
    SIXES = 7
    PAIR = 8
    THREE_OF_A_KIND = 9
    FOUR_OF_A_KIND = 10
    SMALL_STRAIGHT = 11
    LARGE_STRAIGHT = 12
    TWO_PAIRS = 13
    FULL_HOUSE = 14


# Order matters: PAIR picks the first (highest) match via break, while
# THREE/FOUR_OF_A_KIND keep the last (lowest) match. Do not reorder.
DICE_VALUES = [6, 5, 4, 3, 2, 1]
DICE_COUNT = 5


class Yatzy:
    """Yatzy score calculator with logging of the key scoring stages.

    Logging points implemented in this module:
        1. Module initialisation (INFO, module level).
        2. Incoming roll and category (INFO, :meth:`score`).
        3. Suspicious dice count (WARNING, :meth:`_validate_dice`).
        4. Invalid dice values (ERROR, :meth:`_validate_dice`).
        5. Dice frequency snapshot (DEBUG, :meth:`score`).
        6. Yatzy combination collected (SUCCESS, :meth:`score`).
        7. Unknown category (ERROR, :meth:`score`).
        8. Zero-score result (WARNING, :meth:`score`).
        9. Final score (INFO, :meth:`score`).
    """

    def score(self, dice, category: YatzyCategory) -> int:
        """Calculate the score of a dice roll for the given category.

        Args:
            dice: List of dice values (five dice with faces 1..6 expected).
            category: The scoring category to evaluate.

        Returns:
            The number of points scored by the roll in the given category.

        Raises:
            ValueError: If any die value is outside the 1..6 range, or if an
                unknown category is passed.
        """
        logger.info("Scoring: category={}, dice={}", category.name, dice)

        self._validate_dice(dice)

        dice_frequencies = {i: 0 for i in DICE_VALUES}
        for die in dice:
            dice_frequencies[die] += 1

        logger.debug("Dice frequencies: {}", dice_frequencies)

        result = 0
        match category:
            case YatzyCategory.CHANCE:
                # chance sums the dice
                result = sum(dice)
            case YatzyCategory.YATZY:
                # score for yatzy if all dice are the same
                yatzy_result = 0
                if 5 in dice_frequencies.values():
                    yatzy_result = 50
                    logger.success("Yatzy combination: all five dice are equal, +50 points")
                result = yatzy_result
            case YatzyCategory.ONES:
                # sum all the ones
                result = dice_frequencies[1]
            case YatzyCategory.TWOS:
                # sum all the twos
                result = dice_frequencies[2] * 2
            case YatzyCategory.THREES:
                # sum all the threes
                result = dice_frequencies[3] * 3
            case YatzyCategory.FOURS:
                # sum all the fours
                result = dice_frequencies[4] * 4
            case YatzyCategory.FIVES:
                # sum all the fives
                result = dice_frequencies[5] * 5
            case YatzyCategory.SIXES:
                # sum all the sixes
                result = dice_frequencies[6] * 6
            case YatzyCategory.PAIR:
                # score pair if two dice are the same
                pair_result = 0
                # score highest pair if there is more than one
                for i in DICE_VALUES:
                    if dice_frequencies[i] >= 2:
                        pair_result = i * 2
                        break
                result = pair_result
            case YatzyCategory.THREE_OF_A_KIND:
                # score if three dice are the same
                three_kind_result = 0
                for i in DICE_VALUES:
                    if dice_frequencies[i] >= 3:
                        three_kind_result = i * 3
                result = three_kind_result
            case YatzyCategory.FOUR_OF_A_KIND:
                # score if four dice are the same
                four_kind_result = 0
                for i in DICE_VALUES:
                    if dice_frequencies[i] >= 4:
                        four_kind_result = i * 4
                result = four_kind_result
            case YatzyCategory.SMALL_STRAIGHT:
                # score if dice contains 1,2,3,4,5
                small_straight_result = 0
                count = 0
                for frequency in dice_frequencies.values():
                    if frequency == 1:
                        count += 1
                if count == 5 and dice_frequencies[6] == 0:
                    for die in dice:
                        small_straight_result += die
                result = small_straight_result
            case YatzyCategory.LARGE_STRAIGHT:
                # score if dice contains 2,3,4,5,6
                large_straight_result = 0
                straight_count = 0
                for frequency in dice_frequencies.values():
                    if frequency == 1:
                        straight_count += 1
                if straight_count == 5 and dice_frequencies[1] == 0:
                    for die in dice:
                        large_straight_result += die
                result = large_straight_result
            case YatzyCategory.TWO_PAIRS:
                # score if there are two pairs
                two_pair_result = 0
                pair_count = 0
                for frequency in dice_frequencies.values():
                    if frequency >= 2:
                        pair_count += 1
                if pair_count == 2:
                    for i in DICE_VALUES:
                        if dice_frequencies[i] >= 2:
                            two_pair_result += i * 2
                result = two_pair_result
            case YatzyCategory.FULL_HOUSE:
                # score if there is a pair as well as three of a kind
                full_house_result = 0
                if 2 in dice_frequencies.values() and 3 in dice_frequencies.values():
                    for die in dice:
                        full_house_result += die
                result = full_house_result
            case _:
                logger.error("Unknown category passed: {!r}", category)
                raise ValueError(f"Unknown category: {category}")

        if result == 0:
            logger.warning("Category {} scored 0 points for dice {}", category.name, dice)

        logger.info("Result: category={}, score={}", category.name, result)
        return result

    @staticmethod
    def _validate_dice(dice) -> None:
        """Check the dice roll for suspicious or invalid values.

        A wrong dice count only produces a WARNING: the original kata scored
        any number of dice, and that behaviour is preserved for strict
        equivalence. Values outside the 1..6 range produce an ERROR and
        raise ValueError.

        Args:
            dice: List of dice values to check.

        Returns:
            None.

        Raises:
            ValueError: If any die value is outside the 1..6 range.
        """
        if len(dice) != DICE_COUNT:
            logger.warning(
                "Expected {} dice, got {}: {}. "
                "Scoring will proceed according to the original kata rules.",
                DICE_COUNT, len(dice), dice,
            )

        bad_dice = [die for die in dice if die not in DICE_VALUES]
        if bad_dice:
            logger.error("Invalid dice values: {}. Only faces 1..6 are allowed.", bad_dice)
            raise ValueError(f"Invalid dice values: {bad_dice}")


if __name__ == "__main__":
    game = Yatzy()

    demo_dice = [2, 2, 2, 5, 5]
    logger.info("=== Demo: standard roll {} ===", demo_dice)
    for demo_category in (
        YatzyCategory.CHANCE,
        YatzyCategory.PAIR,
        YatzyCategory.FULL_HOUSE,
        YatzyCategory.YATZY,
    ):
        game.score(demo_dice, demo_category)

    short_roll = [2, 2, 5, 5]
    logger.info("=== Demo WARNING: roll of {} dice instead of {} ===", len(short_roll), DICE_COUNT)
    game.score(short_roll, YatzyCategory.TWO_PAIRS)

    logger.info("=== Demo ERROR: invalid dice faces ===")
    try:
        game.score([1, 2, 3, 4, 7], YatzyCategory.CHANCE)
    except ValueError:
        logger.exception("Invalid dice roll rejected (expected behaviour)")
