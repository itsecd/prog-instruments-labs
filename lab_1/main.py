import argparse
import re


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Имя файла с исходными данными")
    parser.add_argument(
        "-o", "--output_file", type=str, required=True, help="Имя выходного файла"
    )
    return parser.parse_args()


def read_file(filename: str) -> str:
    """
    Чтение содержимого файла
    """
    try:
        with open(filename, encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Файл '{filename}' не был найден") from exc


def extract_last_name_phone(data: str) -> list[tuple[str, str]]:
    """
    Создание шаблона и нахождение подходящих строк
    """
    pattern = r"Фамилия:\s*([^\n0-9]+)\s*(?:.*?\n)*?Номер телефона или email:\s*([\+\d\-\s\(\)]+)(?=\s*\n)"
    return re.findall(pattern, data, re.IGNORECASE)


def normalize_phone(phone: str) -> str:
    """
    Нормировка номера телефона
    """
    phone = phone.strip()
    digits = re.sub(r"[^\d+]", "", phone)

    if digits.startswith("+7"):
        digits = "8" + digits[2:]
    elif not digits.startswith("8"):
        return ""

    digits = re.sub(r"\D", "", digits)

    if len(digits) == 11:
        return digits
    return ""


def create_output_list(data: list[tuple[str, str]]) -> list[str]:
    """
    Создание файла и запись подходящий фамилии и номера телефона
    """
    output: list[str] = []
    for last_name, phone in data:
        norm_phone = normalize_phone(phone)
        if norm_phone:
            output.append(f"{last_name.strip()}: {norm_phone}")
    return output


def write_to_file(filename: str, lines: list[str]) -> None:
    """
    Запись в файл фамилии и номер телефона
    """
    with open(filename, "w", encoding="utf-8") as file:
        file.writelines(line + "\n" for line in lines)


def main() -> None:
    try:
        args = parse_arguments()
        text = read_file(args.input_file)
        extracted = extract_last_name_phone(text)
        output_list = create_output_list(extracted)
        write_to_file(args.output_file, output_list)
        print(f"Результат успешно сохранён в файл {args.output_file}")
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}")
    except OSError as exc:
        print(f"Системная ошибка при работе с файлом: {exc}")


if __name__ == "__main__":
    main()
