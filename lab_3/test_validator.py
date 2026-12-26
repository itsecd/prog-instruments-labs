"""Тесты регулярок из validator.py на примерах форматов из задания."""
import re

from validator import PATTERNS


def test_valid_examples():
    valid = {
        "telephone": "+7-(969)-765-17-05",
        "http_status_message": "226 IM Used",
        "inn": "733499833600",
        "identifier": "62-71/26",
        "ip_v4": "19.121.223.58",
        "latitude": "32.223374",
        "blood_type": "AB+",
        "isbn": "018-1-50114-053-6",
        "uuid": "3a7fb1ca-bdc6-4314-ad9a-6370f7a9657b",
        "date": "2000-02-14",
    }
    for name, value in valid.items():
        assert re.match(PATTERNS[name], value), f"{name}: {value} должно быть валидным"


def test_negative_rh_factor():
    # отрицательный резус в данных пишется знаком U+2212, а не дефисом
    assert re.match(PATTERNS["blood_type"], "O−")
    assert not re.match(PATTERNS["blood_type"], "O -")


def test_invalid_examples():
    invalid = {
        "telephone": "+7(969)765-17-05",          # нет скобок
        "http_status_message": "999 Error",       # код не из 100-599
        "inn": "73349983360",                     # 11 цифр вместо 12
        "identifier": "62-71-26",                 # нет слэша
        "ip_v4": "256.121.223.58",                # октет больше 255
        "latitude": "132.223374",                 # широта больше 90
        "blood_type": "AO+",                      # нет такой группы
        "isbn": "018-1-50114-053",                # не хватает цифры
        "uuid": "3a7fb1ca-bdc6-4314-ad9a-6370f7a965",   # 31 символ
        "date": "2000-13-14",                     # 13-го месяца не бывает
    }
    for name, value in invalid.items():
        assert not re.match(PATTERNS[name], value), f"{name}: {value} должно быть невалидным"
