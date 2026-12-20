"""Unit tests for the FantasyBattle damage calculation logic."""

import pytest

from fantasy_battle import (
    BaseItem,
    BasicBuff,
    Equipment,
    Inventory,
    Player,
    SimpleArmor,
    SimpleEnemy,
    Stats,
    Target,
)
from fantasy_battle.__main__ import main


@pytest.fixture
def standard_equipment() -> Equipment:
    return Equipment(
        left_hand=BaseItem("round shield", 0, 1.4),
        right_hand=BaseItem("Excalibur", 20, 1.5),
        head=BaseItem("helmet of swiftness", 0, 1.2),
        chest=BaseItem("breastplate of steel", 0, 1.4),
        feet=BaseItem("ten league boots", 0, 0.1),
    )


@pytest.fixture
def player(standard_equipment: Equipment) -> Player:
    return Player(Inventory(standard_equipment), Stats(strength=1))


def test_damage_against_buffed_enemy(player: Player) -> None:
    enemy = SimpleEnemy(SimpleArmor(damage_soak=5), [BasicBuff(1.0, 1.0)])
    # base = 20, modifier = 0.1 + 1.4 + 1.5 + 1.2 + 1.4 + 0.1 = 5.7 -> total = 114
    # soak = round(5 * (1.0 + 1)) = 10 -> net = 104
    assert player.calculate_damage(enemy).amount == 104


def test_damage_against_unbuffed_enemy(player: Player) -> None:
    enemy = SimpleEnemy(SimpleArmor(damage_soak=5), [])
    assert player.calculate_damage(enemy).amount == 109


@pytest.mark.parametrize(
    ("armor_soak", "buff_soaks", "expected_damage"),
    [
        (0, [], 114),
        (50, [0.5, 0.5], 14),
        (200, [], 0),  # floor at 0
    ],
)
def test_damage_soak_and_floor(
    player: Player,
    armor_soak: int,
    buff_soaks: list[float],
    expected_damage: int,
) -> None:
    buffs = [BasicBuff(soak, 0.0) for soak in buff_soaks]
    enemy = SimpleEnemy(SimpleArmor(armor_soak), buffs)
    assert player.calculate_damage(enemy).amount == expected_damage


def test_friendly_fire_deals_zero_damage(
    player: Player,
    standard_equipment: Equipment,
) -> None:
    ally = Player(Inventory(standard_equipment), Stats(strength=5))
    assert player.calculate_damage(ally).amount == 0


def test_generic_target_has_zero_soak(player: Player) -> None:
    target = Target()
    assert player.calculate_damage(target).amount == 114


def test_cli_demo_prints_damage(capsys: pytest.CaptureFixture[str]) -> None:
    main()
    captured = capsys.readouterr()
    assert "Player deals 104 damage to enemy." in captured.out
