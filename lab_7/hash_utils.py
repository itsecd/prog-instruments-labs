import hashlib
import random

HASH_MASKS: dict[int, int] = {
    8: 0xFF,
    12: 0xFFF,
    16: 0xFFFF,
}


def generate_string(length: int = 16) -> str:
    """Generate random hex string of exact length using fast C-level randbytes."""
    if length <= 0:
        return ""
    return random.randbytes((length + 1) // 2).hex()[:length]


def get_short_hash(data: str, length: int = 16) -> int:
    """Calculate short hash value (8, 12, or 16 bits) of string."""
    mask = HASH_MASKS.get(length)
    if mask is None:
        raise ValueError("length can only be 8, 12 or 16 bits.")

    digest = hashlib.sha256(data.encode("utf-8")).digest()
    return int.from_bytes(digest[-2:], byteorder="big") & mask