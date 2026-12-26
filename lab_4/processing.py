import re

FEMALE_SEX = {"Ж", "ж", "Женский", "женский"}


def split_forms(content: str) -> list[str]:
    """Разделение содержимого файла на анкеты."""
    content = content.strip()
    if not content:
        raise ValueError("Файл пуст")

    return re.split(r"\n\s*\n", content)


def check_form(form_text: str) -> bool:
    """Проверка имени и пола в анкете."""
    is_female = False
    name_starts_with_a = False

    for line in form_text.splitlines():
        if "Имя:" in line:
            name_value = line.split("Имя:")[1].strip()
            if name_value.startswith("А"):
                name_starts_with_a = True
        elif "Пол:" in line:
            sex_value = line.split("Пол:")[1].strip()
            if sex_value in FEMALE_SEX:
                is_female = True

    return is_female and name_starts_with_a


def filter_forms(forms: list[str]) -> list[str]:
    """Отбор анкет с женскими именами, начинающимися с буквы А."""
    valid_forms = []

    for form_text in forms:
        if check_form(form_text):
            valid_forms.append(form_text)

    return valid_forms
