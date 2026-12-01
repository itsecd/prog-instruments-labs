class TennisGame2:
    SCORE_NAMES = {
        0: "Love",
        1: "Fifteen",
        2: "Thirty",
        3: "Forty",
    }

    def __init__(self, player1_name: str, player2_name: str):
        self.player1_name = player1_name
        self.player2_name = player2_name
        self.p1points = 0
        self.p2points = 0

    def won_point(self, player_name: str) -> None:
        if player_name == self.player1_name:
            self.p1_score()
        else:
            self.p2_score()
            
    def score(self) -> str:
        if self.p1points == self.p2points:
            return self._equal_score()
        if self.p1points>=4 or self.p2points>=4:
            return self._advantage_or_win()
        return self._normal_score()

    def _equal_score(self) -> str:
        if self.p1points < 3:
            return f"{self.SCORE_NAMES[self.p1points]}-All"
        return "Deuce"
    
    def _advantage_or_win(self) -> str:
        diff = self.p1points - self.p2points
        if diff == 1:
            return "Advantage player1"
        if diff == -1:
            return "Advantage player2"
        if diff >= 2:
            return "Win for player1"
        return "Win for player2"
    
    def _normal_score(self) -> str:
        p1 = self.SCORE_NAMES[self.p1points]
        p2 = self.SCORE_NAMES[self.p2points]
        return f"{p1}-{p2}"

    def set_p1_score(self, number: int) -> None:
        for _i in range(number):
            self.p1_score()

    def set_p2_score(self, number: int) -> None:
        for _i in range(number):
            self.p2_score()

    def p1_score(self) -> None:
        self.p1points += 1

    def p2_score(self) -> None:
        self.p2points += 1
