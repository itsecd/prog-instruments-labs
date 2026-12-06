import hashlib
import random

from errors import HashError
from hash_utils import HASH_MASKS


def find_single_collision(length: int) -> tuple[str, str, int, int]:
    """
    Find single collision using fast byte generation and precomputed bit masks.
    :param length: length of short hash value (8, 12, or 16 bits)
    :return: string 1, string 2, hash value, attempts to find
    """
    mask = HASH_MASKS.get(length)
    if mask is None:
        raise ValueError("length can only be 8, 12 or 16 bits.")

    sha256 = hashlib.sha256
    randbytes = random.randbytes
    from_bytes = int.from_bytes

    seen_hashes: dict[int, bytes] = {}
    limit = 100000

    for attempts in range(1, limit + 1):
        curr_bytes = randbytes(8)
        digest = sha256(curr_bytes).digest()
        curr_hash = from_bytes(digest[-2:], "big") & mask

        prev_bytes = seen_hashes.get(curr_hash)
        if prev_bytes is not None:
            if prev_bytes != curr_bytes:
                return prev_bytes.hex(), curr_bytes.hex(), curr_hash, attempts
        else:
            seen_hashes[curr_hash] = curr_bytes

    raise HashError("No collisions were found.")


def run_experiment_series(length: int, experiments: int) -> list[int]:
    """Run a series of collision experiments and return attempt counts."""
    return [find_single_collision(length)[3] for _ in range(experiments)]