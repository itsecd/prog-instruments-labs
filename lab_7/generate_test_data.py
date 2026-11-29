from pathlib import Path
import tempfile
import random
import shutil

folder = Path(tempfile.gettempdir()) / "lab7_profile_data"
folder.mkdir(parents=True, exist_ok=True)

existing_files = list(folder.glob("*.bin"))

if existing_files:
    if len(existing_files) != 123:
        raise SystemExit("Unexpected number of existing test files.")
    print("Test data already exists. No files changed.")
else:
    rng = random.Random(42)

    for i in range(120):
        size = 1024 * 1024 + i * 4096
        data = rng.randbytes(size)
        (folder / f"file_{i:03d}.bin").write_bytes(data)

    shutil.copyfile(
        folder / "file_000.bin",
        folder / "duplicate_000.bin"
    )

    shutil.copyfile(
        folder / "file_010.bin",
        folder / "duplicate_010.bin"
    )

    size = (folder / "file_000.bin").stat().st_size

    (folder / "same_size_different.bin").write_bytes(
        random.Random(777).randbytes(size)
    )

    print("Test data generated successfully.")

print("Test folder:", folder)
print("Files:", len(list(folder.glob("*.bin"))))