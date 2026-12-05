"""Profile the experiment pipeline: where do the scripts spend time and memory.

Usage: python profile_pipeline.py before|after

The CUDA program is replaced by a stub that only prints a fixed execution
time, so the profile shows the cost of the Python part of the pipeline: the
series of experiments (run_experiments.py) and the matrix generator it starts
(generate_matrix.py). The pause between runs is switched off, because it is
a deliberate sleep and not work. Results are written to profiling/.
"""

import cProfile
import io
import os
import pstats
import resource
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_matrix  # noqa: E402
import run_experiments  # noqa: E402

STUB = "#!/bin/sh\necho 'Execution time: 0.125 seconds'\n"
TOP_LINES = 14
GENERATOR_SIZE = 2000


def make_stub(directory: Path) -> str:
    path = directory / "matrix_cuda_stub.sh"
    path.write_text(STUB)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def report(profiler: cProfile.Profile, title: str) -> str:
    out = io.StringIO()
    out.write(f"{title}\n")
    stats = pstats.Stats(profiler, stream=out).strip_dirs()
    stats.sort_stats("cumulative").print_stats(TOP_LINES)
    return out.getvalue()


def profile_series(workdir: Path) -> str:
    """cProfile of the whole series of experiments (6 sizes, 2 blocks, 2 kernels)."""
    run_experiments.PROGRAM_PATH = make_stub(workdir)
    run_experiments.GENERATOR_SCRIPT = str(HERE / "generate_matrix.py")
    run_experiments.PAUSE_SECONDS = 0
    runs = (
        len(run_experiments.MATRIX_SIZES)
        * len(run_experiments.BLOCK_SIZES)
        * len(run_experiments.KERNEL_TYPES)
        * run_experiments.NUM_RUNS
    )

    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    run_experiments.main()
    profiler.disable()
    elapsed = time.perf_counter() - start

    text = f"Series of experiments: {runs} runs, wall time {elapsed:.2f} s\n\n"
    return text + report(profiler, "cProfile, sorted by cumulative time")


def peak_memory_of_generator(workdir: Path) -> float:
    """Peak resident memory (MB) of a separate generator process."""
    subprocess.run(
        [sys.executable, str(HERE / "generate_matrix.py"), str(GENERATOR_SIZE)],
        cwd=workdir,
        check=True,
        capture_output=True,
    )
    peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return peak_kb / 1024


def profile_generator(workdir: Path) -> str:
    """cProfile of one generator run for the largest matrix and its peak memory."""
    peak = peak_memory_of_generator(workdir)

    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    generate_matrix.main(["generate_matrix.py", str(GENERATOR_SIZE)])
    profiler.disable()
    elapsed = time.perf_counter() - start

    text = (
        f"Generator for N={GENERATOR_SIZE}: wall time {elapsed:.2f} s, "
        f"peak resident memory of the process {peak:.0f} MB\n\n"
    )
    return text + report(profiler, "cProfile, sorted by cumulative time")


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in ("before", "after"):
        print("Usage: python profile_pipeline.py before|after")
        return 1
    label = argv[1]
    target = HERE / "profiling"
    target.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        workdir = Path(tmp)
        (target / f"{label}_generator.txt").write_text(
            profile_generator(workdir), encoding="utf-8"
        )
        (target / f"{label}_series.txt").write_text(
            profile_series(workdir), encoding="utf-8"
        )
    print(f"Profiles written to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
