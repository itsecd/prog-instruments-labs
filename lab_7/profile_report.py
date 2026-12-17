import cProfile
import pstats
from pathlib import Path

def profile(command: str, output: Path = Path("profile.txt")) -> None:
    with cProfile.Profile() as profiler:
        exec(compile(command, "<profiled>", "exec"), {})
    with output.open("w", encoding="utf-8") as stream:
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(30)
