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

@pytest.mark.parametrize("dice,category,expected", [
    ([1, 2, 3, 4, 5], YatzyCategory.ONES, 1),
    ([1, 1, 1, 4, 5], YatzyCategory.ONES, 3),
    ([2, 3, 4, 5, 6], YatzyCategory.ONES, 0),
    
    ([2, 2, 3, 4, 5], YatzyCategory.TWOS, 4),
    ([2, 2, 2, 4, 5], YatzyCategory.TWOS, 6),
    
    ([3, 3, 3, 4, 5], YatzyCategory.THREES, 9),
    ([1, 2, 4, 5, 6], YatzyCategory.THREES, 0),

    ([4, 4, 4, 4, 5], YatzyCategory.FOURS, 16),
    
    ([5, 5, 5, 5, 5], YatzyCategory.FIVES, 25),
    
    ([6, 6, 6, 1, 2], YatzyCategory.SIXES, 18),
])
def test_number_categories(game, dice, category, expected):
    """Параметризованный тест для категорий ONES..SIXES."""
    assert game.score(dice, category) == expected

@pytest.mark.parametrize("dice,category,expected", [
    ([1, 2, 3, 4, 5], YatzyCategory.SMALL_STRAIGHT, 15),
    ([2, 3, 4, 5, 6], YatzyCategory.SMALL_STRAIGHT, 0),
    ([1, 2, 3, 4, 6], YatzyCategory.SMALL_STRAIGHT, 0),
    
    ([2, 3, 4, 5, 6], YatzyCategory.LARGE_STRAIGHT, 20),
    ([1, 2, 3, 4, 5], YatzyCategory.LARGE_STRAIGHT, 0),
    
    ([3, 3, 3, 4, 5], YatzyCategory.THREE_OF_A_KIND, 9),
    ([5, 5, 5, 1, 2], YatzyCategory.THREE_OF_A_KIND, 15),
    ([1, 2, 3, 4, 5], YatzyCategory.THREE_OF_A_KIND, 0),

    ([4, 4, 4, 4, 5], YatzyCategory.FOUR_OF_A_KIND, 16),
    ([6, 6, 6, 6, 1], YatzyCategory.FOUR_OF_A_KIND, 24),
    ([1, 2, 3, 4, 5], YatzyCategory.FOUR_OF_A_KIND, 0),
    
    ([3, 3, 5, 5, 6], YatzyCategory.TWO_PAIRS, 16),
    ([2, 2, 4, 4, 4], YatzyCategory.TWO_PAIRS, 12),
    ([1, 2, 3, 4, 5], YatzyCategory.TWO_PAIRS, 0),
])
def test_combination_categories(game, dice, category, expected):
    """Параметризованный тест для комбинаций."""
    assert game.score(dice, category) == expected