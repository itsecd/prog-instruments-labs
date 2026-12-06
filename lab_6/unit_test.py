import pytest

from trivia import Game


@pytest.fixture
def game():
    game = Game()
    game.add('Аня')
    game.add('Борис')
    return game

