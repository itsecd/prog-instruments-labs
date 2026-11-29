"""Константы формата анкет."""

import re

ENCODING = "utf-8"

# Анкета состоит из заголовка (например, "1)") и ещё шести строк с полями.
PROFILE_SIZE = 7
PROFILE_HEADER_PATTERN = re.compile(r"^\d+\)$")

CONTACT_PREFIX = "Номер телефона или email:"

SEPARATOR_WIDTH = 60
