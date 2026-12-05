"""Command line tool: download or read an HTML page and save a table as CSV."""

import argparse
from pathlib import Path
from urllib.request import Request, urlopen

from constants import DEFAULT_ENCODING
from html_table_parser import parse_page, save_csv


def load_page(source: str) -> str:
    """Read a page from a URL or from a local file."""
    if source.startswith(("http://", "https://")):
        request = Request(source, headers={"User-Agent": "Mozilla/5.0"})  # noqa: S310
        with urlopen(request, timeout=30) as response:  # noqa: S310
            return response.read().decode(DEFAULT_ENCODING, errors="replace")
    return Path(source).read_text(encoding=DEFAULT_ENCODING)


def main() -> None:
    """Parse arguments and run the conversion."""
    parser = argparse.ArgumentParser(description="HTML table to CSV converter")
    parser.add_argument("source", help="URL or path of an HTML file")
    parser.add_argument("output", type=Path, help="path of the CSV file")
    parser.add_argument("-t", "--table", type=int, default=0, help="table number")
    args = parser.parse_args()

    header, rows = parse_page(load_page(args.source), args.table)
    save_csv(args.output, header, rows)
    print(f"Saved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
