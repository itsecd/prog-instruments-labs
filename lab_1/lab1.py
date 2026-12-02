import random
from typing import TypeVar, Generic, List, Optional

T = TypeVar('T')

class Set(Generic[T]):
    INITIAL_CAPACITY = 10
    GROWTH_FACTOR = 2.0

    def __init__(self, values: Optional[List[T]] = None):
        self._elements: List[T] = []
        if values:
            for v in values:
                self.insert(v)

    @classmethod
    def from_random(cls, count: int, min_val: T, max_val: T) -> 'Set[T]':
        new_set = cls()
        if isinstance(min_val, int) and isinstance(max_val, int):
            for _ in range(count):
                val = random.randint(min_val, max_val)
                while new_set.contains(val):
                    val = random.randint(min_val, max_val)
                new_set.insert(val)
        elif isinstance(min_val, float) and isinstance(max_val, float):
            for _ in range(count):
                val = random.uniform(min_val, max_val)
                while new_set.contains(val):
                    val = random.uniform(min_val, max_val)
                new_set.insert(val)
        return new_set

    def __len__(self) -> int:
        return len(self._elements)

    def __getitem__(self, index: int) -> T:
        if index >= len(self._elements):
            raise IndexError("Index out of range")
        return self._elements[index]

    def insert(self, value: T) -> None:
        if self.contains(value):
            return
        self._elements.append(value)

    def remove(self, value: T) -> None:
        if self.contains(value):
            self._elements.remove(value)

    def contains(self, value: T) -> bool:
        if isinstance(value, float):
            for el in self._elements:
                if abs(el - value) < 1e-6:
                    return True
            return False
        return value in self._elements

    def clear(self) -> None:
        self._elements.clear()

    def __add__(self, other: 'Set[T]') -> 'Set[T]':
        result = Set(self._elements)
        for el in other._elements:
            result.insert(el)
        return result

    def __sub__(self, other: 'Set[T]') -> 'Set[T]':
        result = Set()
        for el in self._elements:
            if not other.contains(el):
                result.insert(el)
        return result

    def intersection(self, other: 'Set[T]') -> 'Set[T]':
        result = Set()
        for el in self._elements:
            if other.contains(el):
                result.insert(el)
        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Set):
            return False
        if len(self) != len(other):
            return False
        return all(other.contains(el) for el in self._elements)

    def __str__(self) -> str:
        return "{ " + ", ".join(map(str, self._elements)) + " }"


def find_duplicates(arr: List[T]) -> Set[T]:
    seen = Set[T]()
    duplicates = Set[T]()
    for item in arr:
        if seen.contains(item):
            duplicates.insert(item)
        else:
            seen.insert(item)
    return duplicates