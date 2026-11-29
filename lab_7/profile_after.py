
import cProfile
import pstats
import tempfile
from pathlib import Path
from unittest.mock import patch

from duplicate_finder import main

folder = Path(tempfile.gettempdir()) / "lab7_profile_data"

assert len(list(folder.glob("*.bin"))) == 123

profiler = cProfile.Profile()

with (
    patch("builtins.input", side_effect=[str(folder), "NO"]),
    patch("duplicate_finder.Path.home", return_value=folder)
):
    profiler.runcall(main)

with open("profile_after.txt", "w", encoding="utf-8") as output:
    stats = pstats.Stats(profiler, stream=output)
    stats.sort_stats("cumulative")
    stats.print_stats(20)

print("Profiling after optimization completed.")
