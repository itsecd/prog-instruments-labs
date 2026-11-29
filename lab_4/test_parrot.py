import pytest

from lab_4.parrot import (
    AfricanParrot, EuropeanParrot, NorwegianBlueParrot, Parrot, ParrotType,
)


@pytest.mark.parametrize("species,coconuts,voltage,nailed,speed,cry", [
    (ParrotType.EUROPEAN, 0, 0, False, 12.0, "Sqoork!"),
    (ParrotType.AFRICAN, 0, 0, False, 12.0, "Sqaark!"),
    (ParrotType.AFRICAN, 1, 0, False, 3.0, "Sqaark!"),
    (ParrotType.AFRICAN, 2, 0, False, 0.0, "Sqaark!"),
    (ParrotType.NORWEGIAN_BLUE, 0, 0, False, 0.0, "..."),
    (ParrotType.NORWEGIAN_BLUE, 0, 1.5, False, 18.0, "Bzzzzzz"),
    (ParrotType.NORWEGIAN_BLUE, 0, 4, False, 24.0, "Bzzzzzz"),
    (ParrotType.NORWEGIAN_BLUE, 0, 1.5, True, 0.0, "Bzzzzzz"),
])
def test_original_api(species, coconuts, voltage, nailed, speed, cry):
    parrot = Parrot(species, coconuts, voltage, nailed)
    assert parrot.speed() == speed
    assert parrot.cry() == cry


def test_unknown_type():
    with pytest.raises(ValueError, match="Unknown parrot type"):
        Parrot("unknown", 0, 0, False)


def test_specialized_classes_need_only_own_parameters():
    assert EuropeanParrot().speed() == 12.0
    assert AfricanParrot(1).speed() == 3.0
    assert NorwegianBlueParrot(3, True).speed() == 0.0
