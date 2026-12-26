import argparse
import re
import sys
from pathlib import Path

FEMALE_VALUES = frozenset({"ж", "женский"})
NAME_PATTERN = re.compile(r"^[Аа]")
FORM_SEPARATOR = re.compile(r"\n\s*\n")


def load_text(path: Path) -> str:
    """Читает текст из файла, выбрасывая понятные ошибки."""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Файл '{path}' не найден") from exc
    except PermissionError as exc:
        raise PermissionError(f"Нет прав на чтение '{path}'") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Некорректная кодировка файла '{path}'") from exc


def save_forms(path: Path, forms: list[str]) -> None:
    """Сохраняет отфильтрованные анкеты в файл."""
    try:
        path.write_text("\n\n".join(forms), encoding="utf-8")
    except PermissionError as exc:
        raise PermissionError(f"Нет прав на запись в '{path}'") from exc
    except OSError as exc:
        raise OSError(f"Ошибка записи в '{path}'") from exc


def split_forms(raw: str) -> list[str]:
    """Разбивает сырой текст на отдельные анкеты."""
    if not raw.strip():
        raise ValueError("Входной файл пуст")
    return [block.strip() for block in FORM_SEPARATOR.split(raw.strip()) if block.strip()]


def parse_field(block: str, key: str) -> str | None:
    """Возвращает значение поля по ключу или None, если поля нет."""
    prefix = f"{key}:"
    for line in block.splitlines():
        if prefix in line:
            _, _, value = line.partition(prefix)
            return value.strip()
    return None


def is_target_form(block: str) -> bool:
    """Проверяет, подходит ли анкета под условия фильтра."""
    sex = parse_field(block, "Пол")
    name = parse_field(block, "Имя")
    if sex is None or name is None:
        return False
    return sex.lower() in FEMALE_VALUES and bool(NAME_PATTERN.match(name))


def filter_forms(raw: str) -> list[str]:
    """Возвращает список анкет с женским именем на букву А."""
    return [block for block in split_forms(raw) if is_target_form(block)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Фильтрация анкет: женские имена на букву А",
    )
    parser.add_argument("input_file", type=Path, help="Путь к входному файлу")
    parser.add_argument("output_file", type=Path, help="Путь к выходному файлу")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        raw = load_text(args.input_file)
        result = filter_forms(raw)
        print(f"Найдено подходящих анкет: {len(result)}")
        save_forms(args.output_file, result)
    except (FileNotFoundError, PermissionError, ValueError, OSError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()