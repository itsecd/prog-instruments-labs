"""Tests for the compact Tic Tac Toe project."""

import runpy
from pathlib import Path

import pytest

import tictactoe as game


def test_place_marker():
    board = [" "] * 10
    game.place_marker(board, "X", 5)
    assert board == [" ", " ", " ", " ", " ", "X", " ", " ", " ", " "]


@pytest.mark.parametrize(
    "board, position, expected",
    [
        ([" "] * 10, 1, True),
        ([" "] * 10, 9, True),
        (list(" XOXOXOXO "), 1, False),
    ],
)
def test_space_check(board, position, expected):
    assert game.space_check(board, position) is expected


@pytest.mark.parametrize(
    "board, expected",
    [
        (list(" XOXOXOOXX"), True),
        (list(" XOX X O  "), False),
        (["X"] * 10, True),
    ],
)
def test_full_board_check(board, expected):
    assert game.full_board_check(board) is expected


def test_no_winner():
    board = list(" XOX X O  ")
    assert not game.win_check(board, "X")
    assert not game.win_check(board, "O")


@pytest.mark.parametrize(
    "positions",
    [
        (7, 8, 9),
        (4, 5, 6),
        (1, 2, 3),
        (1, 4, 7),
        (2, 5, 8),
        (3, 6, 9),
        (7, 5, 3),
        (1, 5, 9),
    ],
)
@pytest.mark.parametrize("marker", ["X", "O"])
def test_winning_combinations(positions, marker):
    board = [" "] * 10
    for position in positions:
        board[position] = marker
    assert game.win_check(board, marker)
    assert not game.win_check(board, "O" if marker == "X" else "X")


@pytest.mark.parametrize("value, expected", [(0, "Player 1"), (1, "Player 2")])
def test_choose_first(monkeypatch, value, expected):
    def fake_randint(low, high):
        assert (low, high) == (0, 1)
        return value

    monkeypatch.setattr(game.random, "randint", fake_randint)
    assert game.choose_first() == expected


@pytest.mark.parametrize(
    "answer, expected", [("x", ("X", "O")), ("o", ("O", "X"))]
)
def test_player_input(monkeypatch, answer, expected):
    answers = iter(["invalid", answer])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert game.player_input() == expected


def test_player_choice(monkeypatch):
    board = [" "] * 10
    board[5] = "X"
    answers = iter(["0", "10", "5", "7"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert game.player_choice(board) == 7
    assert next(answers, None) is None


@pytest.mark.parametrize("answer, expected", [("Y", True), ("N", False)])
def test_replay(monkeypatch, answer, expected):
    answers = iter(["wrong", answer])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert game.replay() is expected


def test_display_board(monkeypatch, capsys):
    commands = []
    monkeypatch.setattr(
        game.os, "system", lambda command: commands.append(command)
    )
    game.display_board(list(" 123456789"))
    assert commands == ["cls" if game.os.name == "nt" else "clear"]
    assert capsys.readouterr().out.splitlines() == [
        "7 | 8 | 9",
        "--|---|--",
        "4 | 5 | 6",
        "--|---|--",
        "1 | 2 | 3",
    ]


@pytest.mark.parametrize(
    "starter, moves, expected",
    [
        (0, [1, 4, 2, 5, 3], "Congratulations, you have won the game."),
        (0, [1, 4, 2, 5, 9, 6], "Player 2 has won!"),
        (0, [1, 2, 3, 5, 4, 6, 8, 7, 9], "This is a draw!"),
        (1, [1, 2, 3, 5, 4, 6, 8, 7, 9], "This is a draw!"),
    ],
)
def test_game_outcome(monkeypatch, capsys, starter, moves, expected):
    answers = iter(["x", "wrong", "y", *map(str, moves), "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr(game.random, "randint", lambda a, b: starter)
    monkeypatch.setattr(game.os, "system", lambda command: 0)
    game.main()
    assert expected in capsys.readouterr().out
    assert next(answers, None) is None


def test_decline_and_restart(monkeypatch, capsys):
    answers = iter(["x", "n", "y", "o", "n", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr(game, "choose_first", lambda: "Player 1")
    game.main()
    assert capsys.readouterr().out.count("Player 1 will go first.") == 2
    assert next(answers, None) is None


def test_entry_point(monkeypatch, capsys):
    answers = iter(["x", "n", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr(game.random, "randint", lambda a, b: 0)
    monkeypatch.setattr(game.os, "system", lambda command: 0)
    runpy.run_path(str(Path(game.__file__)), run_name="__main__")
    assert "Welcome to the Tic Tac Toe game!" in capsys.readouterr().out
    assert next(answers, None) is None
