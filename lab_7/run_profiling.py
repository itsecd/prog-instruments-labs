"""
Usage: python run_profiling.py <suffix>
  suffix: "before" or "after"

Generates:
  <suffix>.prof              - cProfile binary
  cprofile_<suffix>.txt      - cProfile readable stats
  line_profile_<suffix>.txt  - line_profiler stats for naive_string_matcher
  memory_<suffix>.txt        - memory_profiler summary
"""
import sys
import os
import cProfile
import pstats
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

suffix = sys.argv[1] if len(sys.argv) > 1 else "before"
if suffix not in ("before", "after"):
    print("Usage: python run_profiling.py [before|after]")
    sys.exit(1)

if suffix == "after":
    matcher_mod = importlib.import_module("string_matcher_aft")
    core_mod = importlib.import_module("string_matcher_core_aft")
else:
    matcher_mod = importlib.import_module("string_matcher")
    core_mod = importlib.import_module("string_matcher_core")

compare_sequential_and_parallel = matcher_mod.compare_sequential_and_parallel
naive_string_matcher = core_mod.naive_string_matcher

# Representative workload for the naive matcher (from lab_7/string_matcher.py case E)
HEAVY_TEXT = "3212312131223123" * 800
HEAVY_PATTERN = "123"


def profile_cpu() -> None:
    prof = cProfile.Profile()
    prof.enable()
    compare_sequential_and_parallel()
    prof.disable()

    prof_path = os.path.join(HERE, f"{suffix}.prof")
    prof.dump_stats(prof_path)

    with open(os.path.join(HERE, f"cprofile_{suffix}.txt"), "w") as f:
        pstats.Stats(prof, stream=f).sort_stats("cumtime").print_stats()

    print(f"[cpu]     {prof_path}")
    print(f"[cpu]     {os.path.join(HERE, f'cprofile_{suffix}.txt')}")


def profile_lines() -> None:
    from line_profiler import LineProfiler

    lp = LineProfiler()
    lp.add_function(naive_string_matcher)
    lp.runcall(naive_string_matcher, HEAVY_TEXT, HEAVY_PATTERN)

    out = os.path.join(HERE, f"line_profile_{suffix}.txt")
    with open(out, "w") as f:
        lp.print_stats(stream=f)

    print(f"[line]    {out}")


def profile_memory() -> None:
    from memory_profiler import memory_usage

    mem = memory_usage(
        (naive_string_matcher, (HEAVY_TEXT, HEAVY_PATTERN)),
        interval=0.01,
    )

    out = os.path.join(HERE, f"memory_{suffix}.txt")
    with open(out, "w") as f:
        f.write(f"Workload: text_len={len(HEAVY_TEXT)}, pattern={HEAVY_PATTERN!r}\n")
        f.write(f"Samples: {len(mem)}\n")
        f.write(f"Min memory: {min(mem):.2f} MiB\n")
        f.write(f"Max memory: {max(mem):.2f} MiB\n")
        f.write(f"Delta:      {max(mem) - min(mem):.2f} MiB\n")
        f.write("\nTimeline (MiB):\n")
        for i, m in enumerate(mem):
            f.write(f"  {i * 0.01:5.2f}s  {m:.2f}\n")

    print(f"[memory]  {out}")


if __name__ == "__main__":
    profile_cpu()
    profile_lines()
    profile_memory()