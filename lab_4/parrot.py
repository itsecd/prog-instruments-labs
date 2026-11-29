"""Parrot kata refactoring: behavior per species, small compatibility facade."""
from abc import ABC, abstractmethod
from enum import Enum

BASE_SPEED = 12.0
COCONUT_LOAD_FACTOR = 9.0
MAX_BLUE_SPEED = 24.0


class ParrotType(Enum):
    EUROPEAN = 1
    AFRICAN = 2
    NORWEGIAN_BLUE = 3


class _Species(ABC):
    @abstractmethod
    def speed(self) -> float:
        """Flight speed."""

    @abstractmethod
    def cry(self) -> str:
        """Species-specific cry."""


class EuropeanParrot(_Species):
    def speed(self) -> float:
        return BASE_SPEED

    def cry(self) -> str:
        return "Sqoork!"


class AfricanParrot(_Species):
    def __init__(self, number_of_coconuts: int):
        self.number_of_coconuts = number_of_coconuts

    def speed(self) -> float:
        return max(0.0, BASE_SPEED - COCONUT_LOAD_FACTOR * self.number_of_coconuts)

    def cry(self) -> str:
        return "Sqaark!"


class NorwegianBlueParrot(_Species):
    def __init__(self, voltage: float, nailed: bool):
        self.voltage = voltage
        self.nailed = nailed

    def speed(self) -> float:
        if self.nailed:
            return 0.0
        return min(MAX_BLUE_SPEED, self.voltage * BASE_SPEED)

    def cry(self) -> str:
        return "Bzzzzzz" if self.voltage > 0 else "..."


class Parrot:
    """Compatibility layer: preserve the original public constructor/API."""

    def __init__(self, type_of_parrot, number_of_coconuts, voltage, nailed):
        factories = {
            ParrotType.EUROPEAN: lambda: EuropeanParrot(),
            ParrotType.AFRICAN: lambda: AfricanParrot(number_of_coconuts),
            ParrotType.NORWEGIAN_BLUE: lambda: NorwegianBlueParrot(voltage, nailed),
        }
        try:
            self._species = factories[type_of_parrot]()
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unknown parrot type: {type_of_parrot!r}") from exc

    def speed(self) -> float:
        return self._species.speed()

    def cry(self) -> str:
        return self._species.cry()
