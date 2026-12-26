import argparse
import re
import sys


def read_file(file_path: str) -> str:
    """Читает содержимое файла file_path в строку"""
    try:
        with open(file_path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Файл '{file_path}' не найден") from e
    except PermissionError as e:
        raise PermissionError(
            f"Нет прав для чтения файла '{file_path}'"
        ) from e
    except UnicodeDecodeError as e:
        raise ValueError(f"Ошибка кодировки файла '{file_path}'") from e


def write_file(file_path: str, data: list[str]) -> None:
    """Записывает содержимое списка List[str] в файл file_path"""
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(data))
    except PermissionError as e:
        raise PermissionError(
            f"Нет прав для записи в файл '{file_path}'"
        ) from e
    except OSError as e:
        raise OSError(f"Ошибка записи в файл '{file_path}'") from e


def extract_female_names_starting_with_a(content: str) -> list[str]:
    """Создает список анкет с женскими именами, начинающимися с буквы А"""
    if not content.strip():
        raise ValueError("Файл пуст")

    valid_female_sex = ["Ж", "ж", "Женский", "женский"]

    try:
        forms = re.split(r"\n\s*\n", content.strip())
    except re.error as e:
        raise ValueError(f"Ошибка при чтении анкет: {e}") from e

    valid_forms: list[str] = []

    for form_text in forms:
        is_female = False
        name_starts_with_a = False

        for line in form_text.split("\n"):
            if "Имя:" in line:
                _, _, name_value = line.partition("Имя:")
                name_value = name_value.strip()
                if re.match(r"^[Аа]", name_value):
                    name_starts_with_a = True
            elif "Пол:" in line:
                _, _, sex_value = line.partition("Пол:")
                sex_value = sex_value.strip()
                if sex_value in valid_female_sex:
                    is_female = True

        if is_female and name_starts_with_a:
            valid_forms.append(form_text)

    return valid_forms


def count_forms(forms: list[str]) -> int:
    """Считает количество анкет в списке"""
    return len(forms)


def main() -> None:
    """Точка входа: читает файл, фильтрует анкеты и сохраняет результат."""
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "input_file",
            type=str,
            help="Путь к входному файлу с анкетами",
        )
        parser.add_argument(
            "output_file",
            type=str,
            help="Путь к выходному файлу для сохранения результата",
        )
        args = parser.parse_args()

        content = read_file(args.input_file)
        valid_forms = extract_female_names_starting_with_a(content)
        valid_form_count = count_forms(valid_forms)
        print(f"Количество подходящих анкет: {valid_form_count}")
        write_file(args.output_file, valid_forms)

    except (
        FileNotFoundError,
        PermissionError,
        ValueError,
        OSError,
    ) as e:
        print(f"Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
