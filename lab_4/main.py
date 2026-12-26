import argparse
import sys
from processing import filter_forms, split_forms


def read_file(file_path: str) -> str:
    """
    Читает содержимое файла file_path в строку
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл '{file_path}' не найден")
    except PermissionError:
        raise PermissionError(f"Нет прав для чтения файла '{file_path}'")
    except UnicodeDecodeError:
        raise UnicodeDecodeError("Ошибка кодировки файла.")


def write_file(file_path: str, data: list[str]) -> None:
    """
    Записывает содержимое списка list[str] в файл file_path
    """
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(data))
    except PermissionError:
        raise PermissionError(f"Нет прав для записи в файл '{file_path}'")
    except IOError as e:
        raise IOError(f"Ошибка записи в файл '{file_path}': {e}")


def main() -> None:
    try:
        parser = argparse.ArgumentParser()

        parser.add_argument(
            "input_file", type=str, help="Путь к входному файлу с анкетами"
        )

        parser.add_argument(
            "output_file",
            type=str,
            help="Путь к выходному файлу для сохранения результата",
        )

        args = parser.parse_args()
        content = read_file(args.input_file)
        forms = split_forms(content)
        valid_forms = filter_forms(forms)
        valid_form_count = len(valid_forms)

        print(f"Количество подходящих анкет: {valid_form_count}")

        write_file(args.output_file, valid_forms)
    except Exception as e:
        print(f"Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
