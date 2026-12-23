"""Run the logging-enabled demonstration against the sample target list."""

from pathlib import Path

from lab_5.service import run_logged


def main() -> None:
    base = Path(__file__).parent
    summary = run_logged(
        base / "targets.csv",
        base / "results.json",
        base / "logs" / "sitepulse.log",
    )
    print(summary)


if __name__ == "__main__":
    main()
