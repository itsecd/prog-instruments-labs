def count_wins_slow(matches):
    """Исходный вариант: повторно просматривает матчи для каждого игрока."""
    players = set()
    for player_one, player_two, winner in matches:
        players.add(player_one)
        players.add(player_two)

    result = {}
    for player in players:
        wins = 0
        for player_one, player_two, winner in matches:
            if winner == player:
                wins += 1
        result[player] = wins
    return result
