import pytest
from lab1 import Set, find_duplicates


def test_set_creation_and_insert():
    s = Set[int]()
    s.insert(1)
    s.insert(2)
    s.insert(1)  # Дубликат
    assert len(s) == 2
    assert s.contains(1)
    assert not s.contains(3)


def test_set_operations():
    s1 = Set([1, 2, 3])
    s2 = Set([3, 4, 5])
    
    union = s1 + s2
    assert len(union) == 5
    assert union.contains(1) and union.contains(5)
    
    diff = s1 - s2
    assert len(diff) == 2
    assert diff.contains(1) and diff.contains(2)
    assert not diff.contains(3)


def test_find_duplicates():
    arr = [1, 2, 3, 2, 4, 5, 3, 6, 1]
    dups = find_duplicates(arr)
    assert len(dups) == 3
    assert dups.contains(1) and dups.contains(2) and dups.contains(3)