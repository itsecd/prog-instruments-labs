"""Regular expressions and settings for the HTML table parser."""

import re

TABLE_RE = re.compile(r"<table\b[^>]*>(.*?)</table>", re.IGNORECASE | re.DOTALL)
ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
HEADER_CELL_RE = re.compile(r"<th\b", re.IGNORECASE)

COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL
)
TAG_RE = re.compile(r"<[^>]+>")
FOOTNOTE_RE = re.compile(r"\[\s*(?:\d+|[a-zа-я])\s*\]", re.IGNORECASE)
ENTITY_RE = re.compile(r"&(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")
SPACES_RE = re.compile(r"\s+")

LINK_RE = re.compile(
    r"<a\b[^>]*?href\s*=\s*([\"'])(?P<url>.*?)\1[^>]*>", re.IGNORECASE | re.DOTALL
)
NUMBER_RE = re.compile(r"^[+-]?\d[\d\s]*(?:[.,]\d+)?$")
CAPTION_RE = re.compile(
    r"<caption\b[^>]*>(.*?)</caption>", re.IGNORECASE | re.DOTALL
)

DEFAULT_ENCODING = "utf-8"
