"""Enemy entities."""

from collections.abc import Sequence

from fantasy_battle.gear import Armor, Buff, Target


class SimpleEnemy(Target):
    """Basic enemy with armor and active buffs."""

    armor: Armor
    buffs: Sequence[Buff]

    def __init__(self, armor: Armor, buffs: Sequence[Buff]) -> None:
        self.armor = armor
        self.buffs = buffs
