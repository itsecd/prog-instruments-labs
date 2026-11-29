
import cProfile
import importlib.util
import pstats
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

folder = Path(tempfile.gettempdir()) / "lab7_profile_data"

assert len(list(folder.glob("*.bin"))) == 123

# Get the original version from the first commit
source = subprocess.run(
    ["git", "show", "53bdd77:lab_7/duplicate_finder.py"],
    capture_output=True,
    check=True
).stdout

original_path = Path(tempfile.gettempdir()) / "lab7_original.py"
original_path.write_bytes(source)

spec = importlib.util.spec_from_file_location(
    "original", original_path
)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

profiler = cProfile.Profile()

with (
    patch("builtins.input", side_effect=[str(folder), "NO"]),
    patch.object(Path, "home", return_value=folder)
):
    profiler.runcall(original.main)

with open("profile_before.txt", "w", encoding="utf-8") as output:
    stats = pstats.Stats(profiler, stream=output)
    stats.sort_stats("cumulative")
    stats.print_stats(20)

print("Profiling before optimization completed.")