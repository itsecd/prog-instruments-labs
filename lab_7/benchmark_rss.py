"""Compare peak process RSS before and after optimization."""

import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmark import generate_data


BASELINE = "6a0abd2"
ROWS = 200_000
REPEATS = 5

WORKER = """
import argparse
import hashlib
import io
import json
import resource
import sys
from contextlib import redirect_stdout
from pathlib import Path

import expense_tracker as tracker

tracker.DATA_FILE = Path(sys.argv[1])
output = io.StringIO()

with redirect_stdout(output):
    tracker.cmd_summary(argparse.Namespace(by=sys.argv[2]))

rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

if sys.platform == "darwin":
    rss_mib = rss / 1024**2
else:
    rss_mib = rss / 1024

print(json.dumps({
    "rss_mib": rss_mib,
    "sha256": hashlib.sha256(
        output.getvalue().encode()
    ).hexdigest(),
}))
"""


def measure(directory, dataset, group):
    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            WORKER,
            str(dataset),
            group,
        ],
        cwd=directory,
        text=True,
    )
    return json.loads(result)


def main():
    source = Path(__file__).resolve().parent

    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.platform()}")
    print(f"Dataset rows: {ROWS}")
    print(f"Runs per version: {REPEATS}")
    print(f"Baseline commit: {BASELINE}")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        before = root / "before"
        after = root / "after"

        before.mkdir()
        after.mkdir()

        original = subprocess.check_output(
            [
                "git",
                "show",
                f"{BASELINE}:lab_7/expense_tracker.py",
            ],
            cwd=source,
        )

        (before / "expense_tracker.py").write_bytes(original)

        shutil.copy2(
            source / "expense_tracker.py",
            after / "expense_tracker.py",
        )

        dataset = root / "expenses.csv"
        generate_data(dataset, ROWS)

        for group in ("category", "month"):
            old = []
            new = []

            for _ in range(REPEATS):
                old.append(measure(before, dataset, group))
                new.append(measure(after, dataset, group))

            hashes = {
                item["sha256"] for item in old + new
            }

            assert len(hashes) == 1, "Output mismatch"

            old_rss = [item["rss_mib"] for item in old]
            new_rss = [item["rss_mib"] for item in new]

            old_median = statistics.median(old_rss)
            new_median = statistics.median(new_rss)

            print(f"\nSUMMARY BY {group.upper()}")
            print(f"Before samples: {old_rss}")
            print(f"After samples: {new_rss}")
            print(f"Before RSS: {old_median:.2f} MiB")
            print(f"After RSS: {new_median:.2f} MiB")
            print(
                f"RSS reduction: "
                f"{(1 - new_median / old_median) * 100:.2f}%"
            )
            print(
                f"Memory reduction factor: "
                f"{old_median / new_median:.2f}x"
            )
            print("Output SHA256: identical")


if __name__ == "__main__":
    main()
