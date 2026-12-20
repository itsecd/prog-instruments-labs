"""Equipment items, armor, buffs, and base target type."""


class Target:
    """Base class for entities that can receive damage."""


class Armor:
    """Base armor interface."""

    damage_soak: int


class SimpleArmor(Armor):
    """Armor with a flat base damage soak value."""

    def __init__(self, damage_soak: int) -> None:
        self.damage_soak = damage_soak


class Buff:
    """Base buff interface."""

    soak_modifier: float
    damage_modifier: float


class BasicBuff(Buff):
    """Buff modifying armor soak and damage values."""

    def __init__(self, soak_modifier: float, damage_modifier: float) -> None:
        self.soak_modifier = soak_modifier
        self.damage_modifier = damage_modifier


class Item:
    """Base equipment item interface."""

    base_damage: int
    damage_modifier: float


class BaseItem(Item):
    """Concrete equipment item with name, base damage, and modifier."""

    name: str

    def __init__(
        self,
        name: str,
        base_damage: int,
        damage_modifier: float,
    ) -> None:
        self.name = name
        self.base_damage = base_damage
        self.damage_modifier = damage_modifier
