"""Tests for Tennis scoring behavior and logging events (Lab 5)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from demo import simulate_rally
from logging_config import configure_logging
from tennis import TennisGame, TennisGameDefactored2, TennisGameDefactored3


@pytest.mark.parametrize(
    ("p1_points", "p2_points", "expected"),
    [
        (0, 0, "Love-All"),
        (1, 0, "Fifteen-Love"),
        (3, 3, "Forty-All"),
        (4, 4, "Deuce"),
        (5, 4, "Advantage Alice"),
        (4, 5, "Advantage Bob"),
        (6, 4, "Win for Alice"),
        (4, 6, "Win for Bob"),
    ],
)
def test_tennis_scoring(p1_points: int, p2_points: int, expected: str) -> None:
    game = TennisGame("Alice", "Bob")
    for _ in range(p1_points):
        game.won_point("Alice")
    for _ in range(p2_points):
        game.won_point("Bob")
    assert game.score() == expected


def test_logging_emits_init_deuce_advantage_and_win(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tennis")
    game = TennisGame("Alice", "Bob")
    for player in ["Alice", "Bob", "Alice", "Bob", "Alice", "Bob", "Alice", "Bob"]:
        game.won_point(player)
    assert game.score() == "Deuce"
    game.won_point("Alice")
    assert game.score() == "Advantage Alice"
    game.won_point("Alice")
    assert game.score() == "Win for Alice"

    messages = [record.getMessage() for record in caplog.records]
    assert any("Match initialized" in m for m in messages)
    assert any("Match reached Deuce" in m for m in messages)
    assert any("Advantage milestone" in m for m in messages)
    assert any("Match finished" in m for m in messages)


def test_unknown_player_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="tennis")
    for cls in (TennisGame, TennisGameDefactored2, TennisGameDefactored3):
        game = cls("Alice", "Bob")
        game.won_point("Unknown")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 3
    assert all("Unknown player 'Unknown'" in r.getMessage() for r in warnings)


def test_demo_logs_error_and_writes_rotating_log_file(tmp_path: Path) -> None:
    log_file = tmp_path / "tennis_test.log"
    configure_logging(log_file=log_file)
    game = TennisGame("Alice", "Bob")
    result = simulate_rally(game, ["Alice", "", "Bob"])
    assert result == "Fifteen-All"
    content = log_file.read_text(encoding="utf-8")
    assert "ERROR" in content
    assert "Empty player name" in content
    assert "DEBUG" in content
