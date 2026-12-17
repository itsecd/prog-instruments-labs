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

@pytest.mark.parametrize('place, category', [
    (0, 'Pop'), (4, 'Pop'), (8, 'Pop'),
    (1, 'Science'), (5, 'Science'), (9, 'Science'),
    (2, 'Sports'), (6, 'Sports'), (10, 'Sports'),
    (3, 'Rock'), (7, 'Rock'), (11, 'Rock'),
])

def test_category_for_each_place(game, place, category):
    game.places[0] = place
    assert game._current_category == category

@pytest.mark.parametrize('roll, questions_name, category', [
    (1, 'science_questions', 'Science'),
    (2, 'sports_questions', 'Sports'),
    (3, 'rock_questions', 'Rock'),
    (4, 'pop_questions', 'Pop'),
])

def test_roll_asks_question(game, roll, questions_name, category, capsys):
    game.roll(roll)
    questions = getattr(game, questions_name)
    output = capsys.readouterr().out
    assert game.places[0] == roll
    assert len(questions) == 49
    assert questions[0] == f'{category} Question 1'
    assert f'{category} Question 0' in output

def test_roll_wraps_around_board(game):
    game.places[0] = 11
    game.roll(2)
    assert game.places[0] == 1
    assert len(game.science_questions) == 49

@pytest.mark.parametrize('roll, can_leave', [(2, False), (3, True)])
def test_roll_in_penalty_box(game, roll, can_leave):
    game.in_penalty_box[0] = True
    game.roll(roll)
    assert game.is_getting_out_of_penalty_box == can_leave
    assert game.places[0] == (roll if can_leave else 0)
    assert len(game.rock_questions) == (49 if can_leave else 50)

def test_wrong_answer_sends_player_to_penalty_box(game):
    assert game.wrong_answer() is True
    assert game.in_penalty_box[0] is True
    assert game.purses[0] == 0
    assert game.current_player == 1

def test_correct_answer_gives_coin_and_changes_player(game):
    assert game.was_correctly_answered() is True
    assert game.purses[0] == 1
    assert game.current_player == 1

def test_six_coins_ends_game(game):
    game.purses[0] = 5
    assert game.was_correctly_answered() is False
    assert game.purses[0] == 6
    assert game.current_player == 1
