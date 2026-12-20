"""Optimized text-to-HTML converter using bounded-memory chunk escaping."""

from __future__ import annotations

import html as html_converter
from itertools import islice

CHUNK_LINES = 2000


class UnicodeFileToHtmlTextConverter:
    """Converts a UTF-8 text file into an escaped HTML string."""

    def __init__(self, full_filename_with_path: str) -> None:
        self.full_filename_with_path = full_filename_with_path

    def convert_to_html(self) -> str:
        """Read in bounded chunks, escape in bulk, strip trailing spaces, and join."""
        parts: list[str] = []
        with open(self.full_filename_with_path, encoding="utf-8") as file:
            while chunk := list(islice(file, CHUNK_LINES)):
                escaped = html_converter.escape("".join(chunk), quote=True)
                parts.append(
                    "<br />".join(line.rstrip() for line in escaped.splitlines())
                    + "<br />"
                )
        return "".join(parts)
