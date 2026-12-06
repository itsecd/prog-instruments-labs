import pytest

from trivia import Game


@pytest.fixture
def game():
    game = Game()
    game.add('Аня')
    game.add('Борис')
    return game

def test_new_game():
    game = Game()
    assert game.how_many_players == 0
    assert not game.is_playable()
    assert len(game.pop_questions) == 50
    assert len(game.science_questions) == 50
    assert len(game.sports_questions) == 50
    assert len(game.rock_questions) == 50
    assert game.create_rock_question(3) == 'Rock Question 3'

def test_add_players():
    game = Game()
    assert game.add('Аня') is True
    assert not game.is_playable()
    assert game.add('Борис') is True
    assert game.is_playable()
    assert game.players == ['Аня', 'Борис']
    assert game.how_many_players == 2