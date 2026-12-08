import pytest
from unittest.mock import patch, MagicMock
from yatzy2 import Yatzy, YatzyCategory

@pytest.fixture
def game():
    """Фикстура для создания нового экземпляра игры"""
    return Yatzy()

#обычные тесты
def test_chance_sums_all_dice(game):
    """CHANCE: сумма всех кубиков."""
    assert game.score([1,2,3,4,5], YatzyCategory.CHANCE) == 15
    assert game.score([6,6,6,6,6], YatzyCategory.CHANCE) == 30

def test_yatzy_scores_50_points(game):
    """YATZY: все 5 кубиков одинаковы -> 50 очков"""
    assert game.score([4,4,4,4,4], YatzyCategory.YATZY) == 50
    assert game.score([1,1,1,1,1], YatzyCategory.YATZY) == 50

def test_yatzy_scores_0_for_different_dice(game):
    """YATZY: разные кубики → 0 очков."""
    assert game.score([1, 2, 3, 4, 5], YatzyCategory.YATZY) == 0
    assert game.score([6, 6, 6, 6, 5], YatzyCategory.YATZY) == 0

def test_pair_scores_highest_pair(game):
    """PAIR: пара → удвоенное значение наивысшей пары."""
    assert game.score([3, 3, 4, 5, 6], YatzyCategory.PAIR) == 6
    assert game.score([3, 3, 5, 5, 6], YatzyCategory.PAIR) == 10

def test_full_house_scores_sum_of_all_dice(game):
    """FULL_HOUSE: тройка + пара → сумма всех кубиков."""
    assert game.score([2, 2, 2, 5, 5], YatzyCategory.FULL_HOUSE) == 16
    assert game.score([3, 3, 3, 4, 4], YatzyCategory.FULL_HOUSE) == 17