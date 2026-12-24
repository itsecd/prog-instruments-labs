import pytest

from validate_profiles import PATTERNS, parse, valid


def complete_profile() -> dict[str, str]:
    return {
        "surname": "Иванов",
        "name": "Алексей",
        "gender": "Мужской",
        "birth_date": "15.03.1985",
        "phone": "+7 927 345 67 89",
        "city": "Санкт-Петербург",
        "email": "alexey.ivanov@example.org",
        "record_number": "12345",
        "postcode": "123456",
        "department": "Разработка ПО",
    }


def test_ten_patterns_exist() -> None:
    assert len(PATTERNS) == 10


def test_parse_and_validate_complete_profile() -> None:
    lines = [
        "Фамилия: Иванов",
        "Имя: Алексей",
        "Пол: Мужской",
        "Дата рождения: 15.03.1985",
        "Номер телефона или email: +7 927 345 67 89",
        "Город: Санкт-Петербург",
        "Email: alexey.ivanov@example.org",
        "Номер: 12345",
        "Индекс: 123456",
        "Отдел: Разработка ПО",
        "",
    ]

    records = parse(lines)

    assert len(records) == 1
    assert valid(records[0])


def test_contact_field_also_accepts_email() -> None:
    record = complete_profile()
    record["phone"] = "alexey.ivanov@example.org"

    assert valid(record)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("surname", "_Иванов_"),
        ("name", "alex"),
        ("gender", "Other"),
        ("birth_date", "32.13.1985"),
        ("phone", "not a contact"),
        ("city", "Moscow"),
        ("email", "alexey@example"),
        ("record_number", "12a"),
        ("postcode", "12345"),
        ("department", "Разработка!"),
    ],
)
def test_rejects_malformed_fields(field: str, value: str) -> None:
    record = complete_profile()
    record[field] = value

    assert not valid(record)


def test_missing_fields_are_invalid() -> None:
    assert not valid({"surname": "Иванов", "name": "Алексей"})
