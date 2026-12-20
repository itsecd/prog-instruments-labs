"""Demo runner simulating a full tennis match with logging enabled."""

from __future__ import annotations

import logging

from logging_config import configure_logging
from tennis import TennisGame

logger = logging.getLogger("tennis.demo")


def simulate_rally(game: TennisGame, point_winners: list[str]) -> str:
    """Play through a sequence of point winners and log errors on invalid input."""
    logger.info("Starting match simulation with %d rallies", len(point_winners))
    for index, winner in enumerate(point_winners, start=1):
        try:
            if not winner.strip():
                raise ValueError(f"Empty player name at rally #{index}")
            game.won_point(winner)
            current_score = game.score()
            logger.debug("After rally #%d: %s", index, current_score)
        except ValueError:
            logger.exception("Invalid rally event at step #%d", index)
    final_score = game.score()
    logger.info("Simulation complete. Final score: %s", final_score)
    return final_score


def main() -> None:
    """Configure logging and run a sample match reaching Deuce, Advantage, and Win."""
    configure_logging()
    game = TennisGame("Alice", "Bob")
    rallies = [
        "Alice",
        "Bob",
        "Alice",
        "Bob",
        "Alice",
        "Bob",
        "Alice",
        "Bob",
        "",
        "GhostPlayer",
        "Alice",
        "Alice",
        "Alice",
        "Alice",
    ]
    simulate_rally(game, rallies)


if __name__ == "__main__":
    main()
