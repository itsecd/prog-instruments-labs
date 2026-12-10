"""Search candidates whose phone numbers match a given city code (var 7)."""

import argparse
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

DEFAULT_CITY_CODE = "927"

CONTACT_FIELD_RE = re.compile(r"Номер телефона или email:\s*(.*)")
PHONE_RE = re.compile(r"^(?:\+7|8)\s?(\(\d{3}\)|\d{3})\s?\d{3}[-\s]?\d{2}[-\s]?\d{2}$")


def parse_arguments() -> argparse.Namespace:
    """Adds and parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Search candidates by phone code")
    parser.add_argument("filename", help="File to search in")
    parser.add_argument("--output", "-o", help="File to save in search result")
    parser.add_argument(
        "--code",
        "-c",
        default=DEFAULT_CITY_CODE,
        help=f"Phone city code to search (default: {DEFAULT_CITY_CODE})",
    )
    return parser.parse_args()


def iter_candidates(lines: Iterable[str]) -> Iterator[str]:
    """Yield non-empty candidate blocks separated by one or more blank lines."""
    buffer: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if line:
            buffer.append(line)
        elif buffer:
            yield "\n".join(buffer)
            buffer.clear()
    if buffer:
        yield "\n".join(buffer)


def split_candidates(data: str) -> list[str]:
    """Split raw text into a list of candidate blocks."""
    return list(iter_candidates(data.splitlines()))


def write_file(path: Path, data: list[str]) -> None:
    """Write candidate blocks to a file separated by blank lines."""
    content = "\n\n".join(data) + "\n" if data else ""
    path.write_text(content, encoding="utf-8")


def extract_phone_code(candidate: str) -> str | None:
    """Extract 3-digit city code from candidate's phone field if valid."""
    field_match = CONTACT_FIELD_RE.search(candidate)
    if not field_match:
        return None

    phone = field_match.group(1).strip()
    phone_match = PHONE_RE.fullmatch(phone)
    if not phone_match:
        return None

    return phone_match.group(1).strip("()")


def find_candidates_by_phone_number(
    candidates: Iterable[str],
    code: str,
) -> list[str]:
    """Find candidates with matching phone code."""
    return [
        candidate for candidate in candidates if extract_phone_code(candidate) == code
    ]


def main() -> None:
    """Main entry point."""
    args = parse_arguments()
    try:
        input_path = Path(args.filename)
        with input_path.open(encoding="utf-8") as file:
            fulfilling_candidates = find_candidates_by_phone_number(
                iter_candidates(file),
                args.code,
            )

        if fulfilling_candidates:
            for item in fulfilling_candidates:
                print(item)
            print(f"Number of fulfilling candidates: {len(fulfilling_candidates)}")
            if args.output:
                write_file(Path(args.output), fulfilling_candidates)
                print(f"Successfully wrote output to: {args.output}")
        else:
            print("No fulfilling candidates!")
    except OSError as err:
        print(f"Error while working with file: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
