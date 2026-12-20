"""Command-line demo for the FantasyBattle damage calculator."""

from fantasy_battle.enemy import SimpleEnemy
from fantasy_battle.gear import BaseItem, BasicBuff, SimpleArmor
from fantasy_battle.inventory import Equipment, Inventory
from fantasy_battle.player import Player, Stats


def main() -> None:
    """Run a sample damage calculation against a buffed enemy."""
    equipment = Equipment(
        left_hand=BaseItem("round shield", 0, 1.4),
        right_hand=BaseItem("Excalibur", 20, 1.5),
        head=BaseItem("helmet of swiftness", 0, 1.2),
        chest=BaseItem("breastplate of steel", 0, 1.4),
        feet=BaseItem("ten league boots", 0, 0.1),
    )
    player = Player(Inventory(equipment), Stats(strength=1))
    enemy = SimpleEnemy(SimpleArmor(damage_soak=5), [BasicBuff(1.0, 1.0)])
    damage = player.calculate_damage(enemy)
    print(f"Player deals {damage.amount} damage to enemy.")


if __name__ == "__main__":
    main()
