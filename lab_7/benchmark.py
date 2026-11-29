import subprocess
import importlib.util
import io
import statistics
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


folder = Path(tempfile.gettempdir()) / "lab7_profile_data"

assert len(list(folder.glob("*.bin"))) == 123

original_path = Path(tempfile.gettempdir()) / "lab7_original.py"

source = subprocess.run(
    ["git", "show", "53bdd77:lab_7/duplicate_finder.py"],
    capture_output=True,
    check=True
).stdout

original_path.write_bytes(source)

original = load_module("original", original_path)

optimized = load_module(
    "optimized",
    Path(__file__).with_name("duplicate_finder.py")
)


def measure(module):
    output = io.StringIO()

    with (
        patch("builtins.input", side_effect=[str(folder), "NO"]),
        patch.object(Path, "home", return_value=folder),
        redirect_stdout(output)
    ):
        start = time.perf_counter()
        module.main()
        elapsed = time.perf_counter() - start

    result = output.getvalue()

    assert "Total duplicate files found: 2" in result
    assert "Files with errors: 0" in result
    assert "Deletion cancelled." in result

    return elapsed


# Warm-up
measure(original)
measure(optimized)

before = []
after = []

# Seven measurements of each version
for i in range(7):
    if i % 2 == 0:
        before.append(measure(original))
        after.append(measure(optimized))
    else:
        after.append(measure(optimized))
        before.append(measure(original))


before_median = statistics.median(before)
after_median = statistics.median(after)
speedup = before_median / after_median

report = (
    f"Before: {before_median:.4f} s\n"
    f"After: {after_median:.4f} s\n"
    f"Speedup: {speedup:.2f}x\n"
)

print(report)

Path("benchmark_results.txt").write_text(
    report, encoding="utf-8"
)
