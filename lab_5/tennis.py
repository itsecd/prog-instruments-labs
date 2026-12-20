# -*- coding: utf-8 -*-
"""Tennis scoring kata instrumented with structured stdlib logging."""

import logging

logger = logging.getLogger("tennis.game")


def _log_score_event(result, p1_name, p2_name, p1_points, p2_points):
    """Emit structured log events for regular calculations and key milestones."""
    logger.debug(
        "Score calculated for %s vs %s (%d-%d): %s",
        p1_name,
        p2_name,
        p1_points,
        p2_points,
        result,
    )
    if result == "Deuce":
        logger.info("Match reached Deuce (%d-%d)", p1_points, p2_points)
    elif result.startswith("Advantage "):
        logger.info("Advantage milestone: %s (%d-%d)", result, p1_points, p2_points)
    elif result.startswith("Win for "):
        logger.info("Match finished: %s (%d-%d)", result, p1_points, p2_points)


class TennisGameDefactored1:

    def __init__(self, player1Name, player2Name):
        self.player1Name = player1Name
        self.player2Name = player2Name
        self.p1points = 0
        self.p2points = 0
        logger.info(
            "Match initialized [%s]: %s vs %s",
            self.__class__.__name__,
            self.player1Name,
            self.player2Name,
        )

    def won_point(self, playerName):
        if playerName == self.player1Name:
            self.p1points += 1
        elif playerName == self.player2Name:
            self.p2points += 1
        else:
            logger.warning(
                "Unknown player '%s' in match %s vs %s; attributing point to %s "
                "(legacy behavior)",
                playerName,
                self.player1Name,
                self.player2Name,
                self.player2Name,
            )
            self.p2points += 1
        logger.debug(
            "Point awarded to '%s' | raw score: %d-%d",
            playerName,
            self.p1points,
            self.p2points,
        )

    def score(self):
        result = ""
        tempScore = 0
        if self.p1points == self.p2points:
            result = {
                0: "Love-All",
                1: "Fifteen-All",
                2: "Thirty-All",
                3: "Forty-All",
            }.get(self.p1points, "Deuce")
        elif self.p1points >= 4 or self.p2points >= 4:
            minusResult = self.p1points - self.p2points
            if minusResult == 1:
                result = "Advantage " + self.player1Name
            elif minusResult == -1:
                result = "Advantage " + self.player2Name
            elif minusResult >= 2:
                result = "Win for " + self.player1Name
            else:
                result = "Win for " + self.player2Name
        else:
            for i in range(1, 3):
                if i == 1:
                    tempScore = self.p1points
                else:
                    result += "-"
                    tempScore = self.p2points
                result += {
                    0: "Love",
                    1: "Fifteen",
                    2: "Thirty",
                    3: "Forty",
                }[tempScore]
        _log_score_event(
            result, self.player1Name, self.player2Name, self.p1points, self.p2points
        )
        return result


class TennisGameDefactored2:
    def __init__(self, player1Name, player2Name):
        self.player1Name = player1Name
        self.player2Name = player2Name
        self.p1points = 0
        self.p2points = 0
        logger.info(
            "Match initialized [%s]: %s vs %s",
            self.__class__.__name__,
            self.player1Name,
            self.player2Name,
        )

    def won_point(self, playerName):
        if playerName == self.player1Name:
            self.P1Score()
        elif playerName == self.player2Name:
            self.P2Score()
        else:
            logger.warning(
                "Unknown player '%s' in match %s vs %s; attributing point to %s "
                "(legacy behavior)",
                playerName,
                self.player1Name,
                self.player2Name,
                self.player2Name,
            )
            self.P2Score()
        logger.debug(
            "Point awarded to '%s' | raw score: %d-%d",
            playerName,
            self.p1points,
            self.p2points,
        )

    def score(self):
        result = ""
        if self.p1points == self.p2points and self.p1points < 4:
            if self.p1points == 0:
                result = "Love"
            if self.p1points == 1:
                result = "Fifteen"
            if self.p1points == 2:
                result = "Thirty"
            if self.p1points == 3:
                result = "Forty"
            result += "-All"
        if self.p1points == self.p2points and self.p1points > 3:
            result = "Deuce"

        P1res = ""
        P2res = ""
        if self.p1points > 0 and self.p2points == 0:
            if self.p1points == 1:
                P1res = "Fifteen"
            if self.p1points == 2:
                P1res = "Thirty"
            if self.p1points == 3:
                P1res = "Forty"

            P2res = "Love"
            result = P1res + "-" + P2res
        if self.p2points > 0 and self.p1points == 0:
            if self.p2points == 1:
                P2res = "Fifteen"
            if self.p2points == 2:
                P2res = "Thirty"
            if self.p2points == 3:
                P2res = "Forty"

            P1res = "Love"
            result = P1res + "-" + P2res

        if self.p1points > self.p2points and self.p1points < 4:
            if self.p1points == 2:
                P1res = "Thirty"
            if self.p1points == 3:
                P1res = "Forty"
            if self.p2points == 1:
                P2res = "Fifteen"
            if self.p2points == 2:
                P2res = "Thirty"
            result = P1res + "-" + P2res
        if self.p2points > self.p1points and self.p2points < 4:
            if self.p2points == 2:
                P2res = "Thirty"
            if self.p2points == 3:
                P2res = "Forty"
            if self.p1points == 1:
                P1res = "Fifteen"
            if self.p1points == 2:
                P1res = "Thirty"
            result = P1res + "-" + P2res

        if self.p1points > self.p2points and self.p2points >= 3:
            result = "Advantage " + self.player1Name

        if self.p2points > self.p1points and self.p1points >= 3:
            result = "Advantage " + self.player2Name

        if self.p1points >= 4 and self.p2points >= 0 and (self.p1points - self.p2points) >= 2:
            result = "Win for " + self.player1Name
        if self.p2points >= 4 and self.p1points >= 0 and (self.p2points - self.p1points) >= 2:
            result = "Win for " + self.player2Name
        _log_score_event(
            result, self.player1Name, self.player2Name, self.p1points, self.p2points
        )
        return result

    def SetP1Score(self, number):
        logger.debug("Bulk setting %s score +%d", self.player1Name, number)
        for _ in range(number):
            self.P1Score()

    def SetP2Score(self, number):
        logger.debug("Bulk setting %s score +%d", self.player2Name, number)
        for _ in range(number):
            self.P2Score()

    def P1Score(self):
        self.p1points += 1

    def P2Score(self):
        self.p2points += 1


class TennisGameDefactored3:
    def __init__(self, player1Name, player2Name):
        self.p1N = player1Name
        self.p2N = player2Name
        self.p1 = 0
        self.p2 = 0
        logger.info(
            "Match initialized [%s]: %s vs %s",
            self.__class__.__name__,
            self.p1N,
            self.p2N,
        )

    def won_point(self, n):
        if n == self.p1N:
            self.p1 += 1
        elif n == self.p2N:
            self.p2 += 1
        else:
            logger.warning(
                "Unknown player '%s' in match %s vs %s; attributing point to %s "
                "(legacy behavior)",
                n,
                self.p1N,
                self.p2N,
                self.p2N,
            )
            self.p2 += 1
        logger.debug("Point awarded to '%s' | raw score: %d-%d", n, self.p1, self.p2)

    def score(self):
        if self.p1 < 4 and self.p2 < 4:
            p = ["Love", "Fifteen", "Thirty", "Forty"]
            s = p[self.p1]
            result = s + "-All" if (self.p1 == self.p2) else s + "-" + p[self.p2]
        else:
            if self.p1 == self.p2:
                result = "Deuce"
            else:
                s = self.p1N if self.p1 > self.p2 else self.p2N
                result = (
                    "Advantage " + s
                    if ((self.p1 - self.p2) * (self.p1 - self.p2) == 1)
                    else "Win for " + s
                )
        _log_score_event(result, self.p1N, self.p2N, self.p1, self.p2)
        return result


# NOTE: You must change this to point at the one of the three examples that you're working on!
TennisGame = TennisGameDefactored1
