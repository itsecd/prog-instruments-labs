import random


def make_matches(match_count=30000, player_count=600, seed=42):
    if player_count < 2:
        raise ValueError("Для матча нужны как минимум два игрока.")
    rng = random.Random(seed)
    players = [f"Player {i}" for i in range(1, player_count + 1)]
    matches = []
    for _ in range(match_count):
        one, two = rng.sample(players, 2)
        winner = rng.choice((one, two))
        matches.append((one, two, winner))
    return matches
