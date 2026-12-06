from hash_utils import generate_string, get_short_hash


class HashError(Exception):
    """Error raised when collision search fails."""


def find_single_collision(length: int) -> tuple[str, str, int, int]:
    """Find a single hash collision for a given bit length."""
    seen_hashes: dict[int, str] = {}
    attempts = 0
    limit = 100000

    while attempts < limit:
        attempts += 1
        curr_str = generate_string()
        curr_hash = get_short_hash(curr_str, length)
        if curr_hash in seen_hashes:
            if seen_hashes[curr_hash] != curr_str:
                return seen_hashes[curr_hash], curr_str, curr_hash, attempts
        else:
            seen_hashes[curr_hash] = curr_str

    raise HashError("No collisions were found.")


def run_experiment_series(bits: int, count: int) -> list[int]:
    """Run multiple collision experiments and collect attempt counts."""
    results: list[int] = []
    for _ in range(count):
        _, _, _, attempts = find_single_collision(bits)
        results.append(attempts)
    return results