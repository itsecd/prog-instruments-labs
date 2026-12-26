import re

FEMALE_SEX = {"Ж", "ж", "Женский", "женский"}


def split_forms(content: str) -> list[str]:
    """Разделение содержимого файла на анкеты."""
    content = content.strip()
    if not content:
        raise ValueError("Файл пуст")

    return re.split(r"\n\s*\n", content)


def parse_field(line: str) -> tuple[str, str]:
    """Получение названия и значения поля анкеты."""
    if ":" not in line:
        return "", ""

    key, value = line.split(":", 1)
    return key.strip(), value.strip()


def check_form(form_text: str) -> bool:
    """Проверяет пол и первую букву имени."""
    is_female = False
    name_starts_with_a = False

    for line in form_text.splitlines():
        key, value = parse_field(line)

        if key == "Имя" and value.startswith("А"):
            name_starts_with_a = True
        elif key == "Пол" and value in FEMALE_SEX:
            is_female = True

    return is_female and name_starts_with_a


def filter_forms(forms: list[str]) -> list[str]:
    """Отбор анкет с женскими именами, начинающимися с буквы А."""
    valid_forms = []

    for form_text in forms:
        if check_form(form_text):
            valid_forms.append(form_text)

    return valid_forms
