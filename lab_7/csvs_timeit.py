import timeit
from pathlib import Path
from clean_csvs import process_folder

BASE_DIR = Path(__file__).parent

def run_clean():
    process_folder(
        BASE_DIR / "in_data",
        BASE_DIR / "out_data",
        input_delimiter = ";",
        output_delimiter = ",",
        encoding = "utf-16"
    )

ttime = timeit.timeit(
    "run_clean()",
    "from __main__ import run_clean",
    number = 10
)
print("clean_csvs:\t", round(ttime * 1000), "msec")
