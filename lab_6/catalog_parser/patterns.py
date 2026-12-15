"""Regular expressions and field specifications for the catalog."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    """Keep the extraction and validation rules of one field together."""

    name: str
    extractor: re.Pattern[str]
    validator: re.Pattern[str]


def span_pattern(css_class: str) -> re.Pattern[str]:
    """Build an extractor for a span with the specified class."""
    return re.compile(
        r'<span\b[^>]*\bclass\s*=\s*["\']'
        + re.escape(css_class)
        + r'["\'][^>]*>(.*?)</span\s*>',
        re.I | re.S,
    )


CARD = re.compile(
    r'<article\b[^>]*\bclass\s*=\s*["\']product["\'][^>]*>'
    r'(?P<body>.*?)</article\s*>',
    re.IGNORECASE | re.DOTALL,
)
TAG = re.compile(r'<[^>]+>')
SPACE = re.compile(r'\s+')

FIELD_SPECS = (
    FieldSpec(
        "name",
        re.compile(r'<h2\b[^>]*>(.*?)</h2\s*>', re.I | re.S),
        re.compile(r'[^<>\r\n]{1,120}'),
    ),
    FieldSpec("sku", span_pattern("sku"), re.compile(r'[A-Z]{2}-[0-9]{4}')),
    FieldSpec(
        "price",
        span_pattern("price"),
        re.compile(
            r'(?P<rubles>[0-9]+|[0-9]{1,3}(?: [0-9]{3})+)'
            r'(?:,(?P<kopecks>[0-9]{2}))?\s*₽'
        ),
    ),
    FieldSpec(
        "availability",
        span_pattern("availability"),
        re.compile(r'В наличии|Нет в наличии', re.I),
    ),
)
