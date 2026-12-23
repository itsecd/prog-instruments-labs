"""Extract href values from simple HTML anchor tags using regular expressions."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ANCHOR_PATTERN = re.compile(
    r"""<a\b[^>]*?\bhref\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))""",
    re.IGNORECASE,
)


def extract_links(html: str) -> list[str]:
    """Extract href attributes from anchor tags in source order."""
    links: list[str] = []
    for match in ANCHOR_PATTERN.finditer(html):
        url = next(group for group in match.groups() if group is not None)
        links.append(url)
    return links


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html_file", type=Path)
    args = parser.parse_args()
    html = args.html_file.read_text(encoding="utf-8")
    for link in extract_links(html):
        print(link)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
