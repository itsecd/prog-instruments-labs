"""Extraction of HTML tables into lists of rows using regular expressions."""

import csv
import html
from pathlib import Path

from constants import (
    CAPTION_RE,
    CELL_RE,
    COMMENT_RE,
    FOOTNOTE_RE,
    HEADER_CELL_RE,
    LINK_RE,
    NUMBER_RE,
    ROW_RE,
    SCRIPT_STYLE_RE,
    SPACES_RE,
    TABLE_RE,
    TAG_RE,
)


def remove_noise(page: str) -> str:
    """Remove comments, scripts and styles from the page."""
    page = COMMENT_RE.sub("", page)
    return SCRIPT_STYLE_RE.sub("", page)


def clean_cell(raw_cell: str) -> str:
    """Turn the HTML of a cell into plain text without footnote marks."""
    text = TAG_RE.sub(" ", raw_cell)
    text = html.unescape(text)
    text = FOOTNOTE_RE.sub("", text)
    return SPACES_RE.sub(" ", text).strip()


def normalize_number(value: str) -> str:
    """Convert numbers like '1 130 000,5' to '1130000.5'; keep other text."""
    candidate = value.replace("\xa0", " ").strip()
    if not NUMBER_RE.match(candidate):
        return value
    return SPACES_RE.sub("", candidate).replace(",", ".")


def find_links(raw_cell: str) -> list[str]:
    """Return all link addresses of a cell."""
    return [match.group("url") for match in LINK_RE.finditer(raw_cell)]


def find_tables(page: str) -> list[str]:
    """Return the inner HTML of every table of the page."""
    return TABLE_RE.findall(remove_noise(page))


def get_caption(table: str) -> str:
    """Return the caption of a table or an empty string."""
    match = CAPTION_RE.search(table)
    return clean_cell(match.group(1)) if match else ""


def parse_table(table: str) -> tuple[list[str], list[list[str]]]:
    """Split a table into the header and the data rows."""
    header: list[str] = []
    rows: list[list[str]] = []
    for row_html in ROW_RE.findall(table):
        cells = CELL_RE.findall(row_html)
        if not cells:
            continue
        values = [normalize_number(clean_cell(cell)) for cell in cells]
        if not header and HEADER_CELL_RE.search(row_html):
            header = values
        else:
            rows.append(values)
    return header, rows


def parse_page(page: str, table_index: int = 0) -> tuple[list[str], list[list[str]]]:
    """Parse the table with the given number from the page."""
    tables = find_tables(page)
    if not 0 <= table_index < len(tables):
        message = f"table {table_index} not found, page has {len(tables)}"
        raise IndexError(message)
    return parse_table(tables[table_index])


def save_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write the parsed table to a CSV file."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if header:
            writer.writerow(header)
        writer.writerows(rows)
