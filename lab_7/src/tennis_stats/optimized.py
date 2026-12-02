from collections import Counter


def count_wins_fast(matches):
    """Оптимизированный вариант: один проход по матчам."""
    players = set()
    wins = Counter()
    for player_one, player_two, winner in matches:
        players.add(player_one)
        players.add(player_two)
        wins[winner] += 1
    return {player: wins[player] for player in players}
