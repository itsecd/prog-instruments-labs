"""Search candidates whose phone numbers match a given city code (var 7)."""

import argparse
import re

CONTACT_FIELD_RE = re.compile(r"Номер телефона или email:\s*(.*)")
PHONE_RE = re.compile(
    r"^(?:\+7|8)\s?(\(\d{3}\)|\d{3})\s?\d{3}[-\s]?\d{2}[-\s]?\d{2}$"
)


def parse_arguments() -> argparse.Namespace:
    """Adds and parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Search candidates by phone code")
    parser.add_argument("filename", help="File to search in")
    parser.add_argument("--output", "-o", help="File to save in search result")
    return parser.parse_args()


def read_file(path: str) -> str:
    """Read file and return its content."""
    try:
        with open(path, encoding="utf-8") as file:
            return file.read()
    except IOError as err:
        raise IOError(f"Wasn't able to read file at {path}: {err}")


def write_file(path: str, data: list[str]) -> None:
    """Write data to file."""
    try:
        with open(path, "w", encoding="utf-8") as file:
            file.write("\n\n".join(data))
    except IOError as err:
        raise IOError(f"Wasn't able to write file at {path}: {err}")


def split_candidates(data: str) -> list[str]:
    """Split data to list of candidates."""
    return re.split(r"\n{2}", data)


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


def find_candidates_by_phone_number(candidates: list[str], code: str) -> list[str]:
    """Find candidates with matching phone code."""
    return [
        candidate
        for candidate in candidates
        if extract_phone_code(candidate) == code
    ]


def main() -> None:
    """Main function."""
    try:
        args = parse_arguments()
        data = read_file(args.filename)
        candidates = split_candidates(data)
        fulfilling_candidates = find_candidates_by_phone_number(candidates, "927")
        if fulfilling_candidates:
            for item in fulfilling_candidates:
                print(item)
            print(f"Number of fulfilling candidates: {len(fulfilling_candidates)}")
            if args.output:
                write_file(args.output, fulfilling_candidates)
                print(f"Successfully write output to: {args.output}")
        else:
            print("No fulfilling candidates!")
    except Exception as err:
        print(f"Error while working with file: {err}")


if __name__ == "__main__":
    main()