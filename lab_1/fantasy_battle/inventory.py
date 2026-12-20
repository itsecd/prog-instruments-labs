"""Player equipment slots and inventory."""

from fantasy_battle.gear import Item


class Equipment:
    """Equipped items across all five gear slots."""

    def __init__(
        self,
        left_hand: Item,
        right_hand: Item,
        head: Item,
        chest: Item,
        feet: Item,
    ) -> None:
        self.left_hand = left_hand
        self.right_hand = right_hand
        self.head = head
        self.chest = chest
        self.feet = feet

    def all_items(self) -> tuple[Item, ...]:
        """Return all equipped items in a single tuple."""
        return (self.left_hand, self.right_hand, self.head, self.chest, self.feet)


class Inventory:
    """Container holding a player's equipped gear."""

    def __init__(self, equipment: Equipment) -> None:
        self.equipment = equipment
