"""Player stats, damage value object, and combat damage calculation."""

from fantasy_battle.enemy import SimpleEnemy
from fantasy_battle.gear import Target
from fantasy_battle.inventory import Inventory

STRENGTH_MODIFIER_STEP = 0.1


class Stats:
    """Character combat statistics."""

    def __init__(self, strength: int) -> None:
        self.strength = strength


class Damage:
    """Calculated damage amount."""

    amount: int

    def __init__(self, amount: int) -> None:
        self.amount = amount


class Player(Target):
    """Playable character capable of calculating attack damage."""

    def __init__(self, inventory: Inventory, stats: Stats) -> None:
        self.stats = stats
        self.inventory = inventory

    def calculate_damage(self, other: Target) -> Damage:
        """Calculate net damage dealt to ``other`` after modifiers and soak."""
        base_damage = self.__get_base_damage()
        damage_modifier = self.__get_damage_modifier()
        total_damage = round(base_damage * damage_modifier)
        soak = self.__get_soak(other, total_damage)
        return Damage(max(0, total_damage - soak))

    def __get_base_damage(self) -> int:
        return sum(item.base_damage for item in self.inventory.equipment.all_items())

    def __get_damage_modifier(self) -> float:
        strength_modifier = self.stats.strength * STRENGTH_MODIFIER_STEP
        items_modifier = sum(
            item.damage_modifier for item in self.inventory.equipment.all_items()
        )
        return strength_modifier + items_modifier

    def __get_soak(self, other: Target, total_damage: int) -> int:
        if isinstance(other, Player):
            # Friendly fire is disabled until explicitly implemented.
            return total_damage
        if isinstance(other, SimpleEnemy):
            buff_multiplier = sum(buff.soak_modifier for buff in other.buffs) + 1
            return round(other.armor.damage_soak * buff_multiplier)
        return 0
