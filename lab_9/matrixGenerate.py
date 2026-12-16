import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

if __package__:
    from .matrix_io import write_matrix
else:
    from matrix_io import write_matrix

CONFIG_DIR = Path(__file__).with_name("configs")


def load_settings(args: argparse.Namespace) -> tuple[int, Path, Path]:
    base = OmegaConf.load(CONFIG_DIR / "base.yaml")
    OmegaConf.set_struct(base, True)
    profile = OmegaConf.load(CONFIG_DIR / f"{args.profile}.yaml")
    settings = OmegaConf.merge(base, profile)
    if args.size is not None:
        settings.matrix.size = args.size

    size = settings.matrix.size
    if type(size) is not int or size < 1:
        raise ValueError("matrix.size must be a positive integer")

    first = args.matrix1_file
    if first is None:
        first = settings.output.first
    second = args.matrix2_file
    if second is None:
        second = settings.output.second
    if not isinstance(first, str) or not first.strip():
        raise ValueError("output.first must be a non-empty path")
    if not isinstance(second, str) or not second.strip():
        raise ValueError("output.second must be a non-empty path")

    first_path, second_path = Path(first), Path(second)
    if first_path.resolve() == second_path.resolve() or (
        first_path.exists()
        and second_path.exists()
        and first_path.samefile(second_path)
    ):
        raise ValueError("matrix output paths must differ")
    return size, first_path, second_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate two square integer matrices")
    parser.add_argument("--profile", choices=("dev", "prod"), default="prod")
    parser.add_argument("-s", "--size", type=int)
    parser.add_argument("-m1", "--matrix1-file")
    parser.add_argument("-m2", "--matrix2-file")
    args = parser.parse_args()

    try:
        size, first, second = load_settings(args)
        for path in (first, second):
            matrix = np.random.randint(-1000, 1000, (size, size))
            write_matrix(path, matrix, size)
            print(f"{size} × {size}: {path}")
    except (OSError, ValueError, OmegaConfBaseException) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
