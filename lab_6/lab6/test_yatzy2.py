import pytest
from unittest.mock import patch, MagicMock
from yatzy2 import Yatzy, YatzyCategory

@pytest.fixture
def game():
    """Фикстура для создания нового экземпляра игры"""
    return Yatzy()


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


def test_logging_on_yatzy_combination(game):
    """Проверка, что при выпадении YATZY логируется SUCCESS."""
    with patch('yatzy2.logger') as mock_logger:
        result = game.score([5, 5, 5, 5, 5], YatzyCategory.YATZY)
        assert result == 50
        mock_logger.success.assert_called_once_with(
            "Yatzy combination: all five dice are equal, +50 points"
        )


def test_validation_logs_warning_for_wrong_dice_count(game):
    """Проверка, что при неправильном количестве кубиков логируется WARNING."""
    with patch('yatzy2.logger') as mock_logger:
        result = game.score([1, 2, 3, 4], YatzyCategory.CHANCE)
        assert result == 10
        mock_logger.warning.assert_called()
        warning_call = mock_logger.warning.call_args[0][0]
        assert "Expected 5 dice, got 4" in warning_call


def test_validation_raises_error_for_invalid_dice_values(game):
    """Проверка, что при невалидных значениях кубиков выбрасывается ValueError."""
    with patch('yatzy2.logger') as mock_logger:
        with pytest.raises(ValueError, match="Invalid dice values: \\[7\\]"):
            game.score([1, 2, 3, 4, 7], YatzyCategory.CHANCE)
        mock_logger.error.assert_called()
        error_call = mock_logger.error.call_args[0][0]
        assert "Invalid dice values" in error_call


def test_logging_on_zero_score(game):
    """Проверка, что при нулевом результате логируется WARNING."""
    with patch('yatzy2.logger') as mock_logger:
        result = game.score([1, 2, 3, 4, 5], YatzyCategory.YATZY)
        assert result == 0
        mock_logger.warning.assert_called()
        warning_call = mock_logger.warning.call_args[0][0]
        assert "Category YATZY scored 0 points" in warning_call


def test_equal_score_deuce(game):
    """Проверка Deuce (ничья при 3+ очках у каждого)."""
    assert game.score([3, 3, 4, 5, 6], YatzyCategory.CHANCE) == 21
    assert game.score([4, 4, 4, 4, 4], YatzyCategory.YATZY) == 50


def test_advantage_and_win_scenarios(game):
    """Проверка сценариев преимущества и победы."""
    assert game.score([4, 4, 4, 4, 5], YatzyCategory.FOUR_OF_A_KIND) == 16
    assert game.score([6, 6, 6, 6, 6], YatzyCategory.YATZY) == 50