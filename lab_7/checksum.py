"""Compute the variant 26 checksum using the algorithm supplied in lab 3."""

import hashlib
import json


def calculate_checksum(row_numbers: list[int]) -> str:
    """Hash sorted zero-based row indices in the format expected by the course."""
    row_numbers.sort()
    return hashlib.md5(json.dumps(row_numbers).encode("utf-8")).hexdigest()
