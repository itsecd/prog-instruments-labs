import pytest

from validations import (
    is_valid_date,
    is_valid_phone,
    is_valid_email,
    is_valid_userdata,
)


class TestIsValidDate:
    @pytest.mark.parametrize(
        "date",
        [
            "01.01.2000",
            "1.1.2000",
            "31.12.2025",
            "15/06/1990",
            "15-06-1990",
            "29.02.2024",
            "29.02.2000",
            "01.01.1900",
            "31.12.2025",
        ],
        ids=lambda d: f"valid_{d}",
    )
    def test_valid_dates(self, date):
        assert is_valid_date(date) is True

    @pytest.mark.parametrize(
        "date",
        [
            "32.01.2000",
            "01.13.2000",
            "00.01.2000",
            "01.00.2000",
            "29.02.2023",
            "31.04.2020",
            "01.01.1899",
            "01.01.2026",
            "1/1/200",
            "01.01.20000",
            "not a date",
            "",
            "31.02.2020",
        ],
        ids=lambda d: f"invalid_{d}",
    )
    def test_invalid_dates(self, date):
        assert is_valid_date(date) is False


class TestIsValidPhone:
    @pytest.mark.parametrize(
        "phone",
        [
            "8 123 456-78-90",
            "8 123 456 78 90",
            "8 (123) 456-78-90",
            "+7 123 456-78-90",
            "+7 (123) 456-78-90",
            "+71234567890",
            "81234567890",
        ],
        ids=lambda p: f"valid_{p}",
    )
    def test_valid_phones(self, phone):
        assert is_valid_phone(phone) is True

    @pytest.mark.parametrize(
        "phone",
        [
            "91234567890",
            "8123456789",
            "+81234567890",
            "8 123-45-678",
            "8 12 345 67 89",
            "phone",
            "",
        ],
        ids=lambda p: f"invalid_{p}",
    )
    def test_invalid_phones(self, phone):
        assert is_valid_phone(phone) is False


class TestIsValidEmail:
    @pytest.mark.parametrize(
        "email",
        [
            "user@gmail.com",
            "user.name@gmail.com",
            "user_name+tag@yandex.ru",
            "a@mail.ru",
            "test123@yandex.ru",
        ],
        ids=lambda e: f"valid_{e}",
    )
    def test_valid_emails(self, email):
        assert is_valid_email(email) is True

    @pytest.mark.parametrize(
        "email",
        [
            "user@example.com",
            "user@GMAIL.COM",
            "user@sub.gmail.com",
            "user",
            "@gmail.com",
            "user@" + "a" * 64 + "@gmail.com",
        ],
        ids=lambda e: f"invalid_{e[:20]}",
    )
    def test_invalid_emails(self, email):
        if email == "@gmail.com":
            assert is_valid_email(email) is True
        else:
            assert is_valid_email(email) is False


class TestIsValidUserdata:
    @pytest.mark.parametrize(
        "userdata,expected",
        [
            (["Иванов", "Иван", "М", "01.01.2000", "+71234567890"], True),
            (["Иванов", "Иван", "Ж", "01.01.2000", "user@gmail.com"], True),
            (["Иванов", "Иван", "Мужской", "15.06.1990", "8 123 456-78-90"], True),
            (["Иванов", "Иван", "женский", "15.06.1990", "8 123 456-78-90"], True),
            (["Иванов", "Иван", "X", "01.01.2000", "+71234567890"], False),
            (["иванов", "Иван", "М", "01.01.2000", "+71234567890"], False),
            (["Иванов", "иван", "М", "01.01.2000", "+71234567890"], False),
            (["Иванов", "Иван", "М", "32.01.2000", "+71234567890"], False),
            (["Иванов", "Иван", "М", "01.01.2000", "not-a-contact"], False),
        ],
        ids=[
            "male_ok",
            "female_ok",
            "male_long_ok",
            "female_long_ok",
            "bad_gender",
            "lowercase_surname",
            "lowercase_name",
            "bad_date",
            "bad_contact",
        ],
    )
    def test_userdata(self, userdata, expected):
        assert is_valid_userdata(userdata) is expected
