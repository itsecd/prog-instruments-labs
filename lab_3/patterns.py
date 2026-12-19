import re

CARD_PATTERN = re.compile(
    r"""
    <a\b[^>]*?
    class="[^"]*?\bsearch_result_row\b[^"]*"
    [^>]*>
    .*?
    </a>
    """,
    re.VERBOSE | re.DOTALL,
)

URL_AND_ID_PATTERN = re.compile(
    r"""
    href="(?P<url>https://store\.steampowered\.com/
    (?P<entity_type>app|sub|bundle)/
    (?P<item_id>\d+)
    (?:/[^"?]*)?)
    """,
    re.VERBOSE,
)

TITLE_PATTERN = re.compile(
    r'<span\s+class="[^"]*\btitle\b[^"]*">(?P<title>[^<]+)</span>',
)

RELEASE_DATE_PATTERN = re.compile(
    r"""
    class="[^"]*\bsearch_released\b[^"]*">\s*
    (?P<release_date>[^<]*?)
    \s*</div>
    """,
    re.VERBOSE,
)

REVIEW_PATTERN = re.compile(
    r"""
    data-tooltip-html="
    (?P<review_verdict>[^"&<]+?)
    (?:&lt;br&gt;|<br\s*/?>)
    (?P<positive_pct>\d{1,3})%
    \s+из\s+
    (?P<reviews_count>\d{1,3}(?:[, \u00a0]\d{3})+|\d+)
    \s+обзор(?:ов|а)?
    """,
    re.VERBOSE,
)

DATA_DISCOUNT_PATTERN = re.compile(
    r'\bdata-(?:bundle)?discount="(?P<discount_pct>100|[1-9]\d?)"',
)

DISCOUNT_PATTERN = re.compile(
    r"""
    class="[^"]*\b(?:discount_pct|search_discount)\b[^"]*"[^>]*>
    \s*(?:<[^>]+>\s*)*
    (?:До\s+|Up\s+to\s+)?
    [-−–]\s*(?P<discount_pct>100|[1-9]\d?)\s*%
    """,
    re.VERBOSE | re.IGNORECASE,
)

ORIGINAL_PRICE_PATTERN = re.compile(
    r"""
    class="[^"]*\bdiscount_original_price\b[^"]*">\s*
    (?P<original_price_raw>[^<]+?)
    \s*</div>
    """,
    re.VERBOSE,
)

FINAL_PRICE_PATTERN = re.compile(
    r"""
    class="[^"]*\bdiscount_final_price\b[^"]*">\s*
    (?P<final_price_raw>[^<]+?)
    \s*</div>
    """,
    re.VERBOSE,
)

PLATFORMS_PATTERN = re.compile(
    r'class="[^"]*\bplatform_img\s+(?P<platform>win|mac|linux)\b',
)

PRICE_VALUE_PATTERN = re.compile(
    r"""
    (?P<is_free>\bБесплатн(?:о|ая)\b|\bFree(?:\s+To\s+Play)?\b)
    |
    (?:
        (?P<currency_prefix>[$€£¥₽])?\s*
        (?P<amount>
            \d{1,3}(?:[ \u00a0,]\d{3})+(?:[.,]\d{2})?
            |
            \d+(?:[.,]\d{2})?
        )
        \s*(?P<currency_suffix>[pр]уб\.?|₽|RUB|₴|₸|€)?
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

SINGLE_FIELD_PATTERNS: tuple[re.Pattern[str], ...] = (
    URL_AND_ID_PATTERN,
    TITLE_PATTERN,
    RELEASE_DATE_PATTERN,
    REVIEW_PATTERN,
    DATA_DISCOUNT_PATTERN,
    DISCOUNT_PATTERN,
    ORIGINAL_PRICE_PATTERN,
    FINAL_PRICE_PATTERN,
)
