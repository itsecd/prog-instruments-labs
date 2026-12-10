
"""Tennis scoring logic."""


class TennisGame:
    """Calculate the score of a tennis game for two players."""

    _POINT_NAMES = ("Love", "Fifteen", "Thirty", "Forty")

    _DEUCE_THRESHOLD = 3
    _WIN_THRESHOLD = 4
    _WIN_MARGIN = 2

    def __init__(self, player1: str, player2: str) -> None:
        self.player1 = player1
        self.player2 = player2
        self._points = [0, 0]

    def _get_player_index(self, player: int | str) -> int:
        """Return the index of the player."""

        if isinstance(player, int) and not isinstance(player, bool):
            if player in (1, 2):
                return player - 1

        elif isinstance(player, str):
            if player == self.player1 and player != self.player2:
                return 0
            if player == self.player2 and player != self.player1:
                return 1

        raise ValueError(f"Unknown player: {player}")

    def won_point(self, player: int | str) -> None:
        """Add one point to the specified player."""

        player_index = self._get_player_index(player)
        self._points[player_index] += 1

    def _get_equal_score(self, first: int) -> str:
        """Return score when both players have equal points."""

        if first >= self._DEUCE_THRESHOLD:
            return "Deuce"

        return f"{self._POINT_NAMES[first]}-All"

    def _get_advantage_or_win(self, difference: int) -> str:
        """Return advantage or win result."""

        if abs(difference) >= self._WIN_MARGIN:
            if difference > 0:
                return f"Win for {self.player1}"
            return f"Win for {self.player2}"

        if difference > 0:
            return f"Advantage {self.player1}"

        return f"Advantage {self.player2}"

    def score(self) -> str:
        """Return the current tennis score."""

        first, second = self._points

        if first == second:
            return self._get_equal_score(first)

        if max(first, second) >= self._WIN_THRESHOLD:
            return self._get_advantage_or_win(first - second)

        return (
            f"{self._POINT_NAMES[first]}-"
            f"{self._POINT_NAMES[second]}"
        )
