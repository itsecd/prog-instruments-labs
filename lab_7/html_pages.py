"""Optimized HTML page converter with binary offset indexing."""

from __future__ import annotations

import html as html_converter

PAGE_BREAK_MARKER = b"PAGE_BREAK"
PAGE_BREAK_STR = "PAGE_BREAK"


class HtmlPagesConverter:
    """Indexes page breaks by byte offset and renders individual HTML pages."""

    def __init__(self, filename: str) -> None:
        """Scan ``filename`` in binary mode and record exact byte offsets."""
        self.filename = filename
        self.breaks: list[int] = [0]
        offset = 0
        with open(self.filename, "rb") as file:
            for raw_line in file:
                offset += len(raw_line)
                if PAGE_BREAK_MARKER in raw_line:
                    self.breaks.append(offset)
        self.breaks.append(offset)

    def get_html_page(self, page: int) -> str:
        """Return escaped HTML for the zero-indexed ``page``."""
        page_start = self.breaks[page]
        page_end = self.breaks[page + 1]
        if page_end <= page_start:
            return ""

        with open(self.filename, "rb") as file:
            file.seek(page_start)
            raw_chunk = file.read(page_end - page_start)

        escaped_chunk = html_converter.escape(raw_chunk.decode("utf-8"), quote=True)
        rendered_lines = [
            line.rstrip()
            for line in escaped_chunk.splitlines()
            if PAGE_BREAK_STR not in line
        ]
        if not rendered_lines:
            return ""
        return "<br />".join(rendered_lines) + "<br />"
