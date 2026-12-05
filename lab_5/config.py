"""Shared constants of the CUDA matrix multiplication experiments."""

from pathlib import Path

MATRIX_A_FILE = "matrixA.txt"
MATRIX_B_FILE = "matrixB.txt"
RESULT_FILE = "result.txt"
PROGRAM_PATH = "matrix_cuda.exe"
GENERATOR_SCRIPT = "generate_matrix.py"
RESULTS_FILE = "experiment_results.csv"
PLOTS_DIR = Path("plots")

MATRIX_SIZES = [200, 400, 800, 1200, 1600, 2000]
BLOCK_SIZES = [16, 32]
NUM_RUNS = 3
PAUSE_SECONDS = 0.5

KERNEL_BASIC = 0
KERNEL_SHARED = 1
KERNEL_TYPES = [KERNEL_BASIC, KERNEL_SHARED]
KERNEL_LOG_NAMES = {KERNEL_BASIC: "basic", KERNEL_SHARED: "shared"}
KERNEL_PLOT_NAMES = {KERNEL_BASIC: "Basic", KERNEL_SHARED: "Shared Memory"}

CSV_HEADER = ["N", "block_size", "kernel_type", "run", "time_seconds"]
EXECUTION_TIME_MARKER = "Execution time:"

MATRIX_FLOAT_FORMAT = "%.6f"
MATRIX_HEADER_ROWS = 1
VERIFY_ATOL = 1e-5

PLOT_DPI = 150
GRID_ALPHA = 0.3
LINE_WIDTH = 2
MARKER_SIZE = 8
FONT_SIZE = 12
FIGURE_SIZE = (12, 8)
PALETTE_POINTS = 4
TIME_PLOT_FILE = "time_comparison.png"
SPEEDUP_PLOT_FILE = "speedup_plot.png"
SPEEDUP_MARKERS = {16: "^", 32: "D"}
DEFAULT_SPEEDUP_MARKER = "D"

WIDE_LINE = 80
MEDIUM_LINE = 60

APP_NAME = "experiments"
LOG_FILE = Path("logs") / "experiments.log"
LOG_MAX_BYTES = 1_000_000
LOG_BACKUP_COUNT = 3
LOG_TEXT_PREVIEW = 200
