import multiprocessing as mp
import os


# Module-level pool, created lazily once. Avoids the ~0.5-1 s spawn cost
# that Windows pays on every mp.Pool() construction.
_POOL: "mp.pool.Pool | None" = None


def _get_pool() -> "mp.pool.Pool":
    global _POOL
    if _POOL is None:
        _POOL = mp.Pool(processes=min(4, os.cpu_count() or 1))
    return _POOL


def naive_string_matcher(text: str, pattern: str) -> list[int]:
    """Find all (possibly overlapping) occurrences of `pattern` in `text`.

    Uses str.find (C implementation) instead of a Python-level
    character-by-character comparison loop. Same public API as before.
    """
    if not pattern:
        # Empty pattern matches at every position, including the end.
        return list(range(len(text) + 1))

    indices: list[int] = []
    start = 0
    while True:
        pos = text.find(pattern, start)
        if pos == -1:
            break
        indices.append(pos)
        start = pos + 1  # +1, not +m, to keep overlapping matches
    return indices


def _search_chunk(args: tuple[str, str, int, int]) -> list[int]:
    """Worker: find occurrences of `pattern` in text[start:end]."""
    text, pattern, start, end = args
    result: list[int] = []
    pos = text.find(pattern, start, end)
    while pos != -1 and pos < end:
        result.append(pos)
        pos = text.find(pattern, pos + 1, end)
    return result


def parallel_naive_string_matcher(
    text: str, pattern: str, chunks: int = 4
) -> list[int]:
    """Parallel search: reused pool + chunking with (m-1) overlap.

    Falls back to sequential search for short texts — the spawn cost
    of a process pool cannot pay off on small inputs.
    """
    if not pattern:
        return list(range(len(text) + 1))

    n = len(text)
    m = len(pattern)
    if n < m:
        return []

    # Threshold: forking a pool is more expensive than just scanning.
    if n < 10_000 or chunks <= 1:
        return naive_string_matcher(text, pattern)

    chunk_size = max(1, n // chunks)
    tasks: list[tuple[str, str, int, int]] = []
    for i in range(chunks):
        start = i * chunk_size
        # Overlap m-1 chars so a match straddling the boundary is not lost.
        end = min(n, (i + 1) * chunk_size + m - 1)
        tasks.append((text, pattern, start, end))

    pool = _get_pool()
    results = pool.map(_search_chunk, tasks)

    # Merge, deduplicate (overlap regions can produce duplicates), sort.
    seen: set[int] = set()
    merged: list[int] = []
    for part in results:
        for idx in part:
            if idx not in seen:
                seen.add(idx)
                merged.append(idx)
    merged.sort()
    return merged