import argparse
import re
from collections.abc import Iterator
from datetime import datetime

CARD_SEPARATOR = re.compile(r"\d+\)\n")
BIRTH_DATE = re.compile(r"(\d{1,2})([-/.])(\d{1,2})\2(\d{4})")


def iter_cards(data: str) -> Iterator[str]:
    start = None
    for separator in CARD_SEPARATOR.finditer(data):
        if start is not None:
            yield data[start:separator.start()]
        start = separator.end()
    if start is not None:
        yield data[start:]


def parse_birth_date(card: str) -> datetime | None:
    match = BIRTH_DATE.search(card)
    if match is None:
        return None

    day, _, month, year = match.groups()
    try:
        birth = datetime.strptime(f"{day}.{month}.{year}", "%d.%m.%Y")
    except ValueError:
        return None
    return birth if birth.year >= 1900 else None


def age_on(birth: datetime, today: datetime) -> int:
    age = today.year - birth.year
    if (today.month, today.day) < (birth.month, birth.day):
        age -= 1
    return age


def get_oldest_and_youngest(data: str) -> tuple[int, str, int, str]:
    oldest = youngest = None
    for card in iter_cards(data):
        birth = parse_birth_date(card)
        if birth is None:
            continue
        if oldest is None or birth < oldest[0]:
            oldest = birth, card
        if youngest is None or birth > youngest[0]:
            youngest = birth, card

    if oldest is None or youngest is None:
        raise ValueError("Нет анкет с валидной датой рождения")

    today = datetime.now()
    return age_on(oldest[0], today), oldest[1], age_on(youngest[0], today), youngest[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file_name", help="type filename")
    args = parser.parse_args()

    try:
        with open(args.file_name, encoding="utf-8") as file:
            data = file.read()
        oldest, oldest_card, youngest, youngest_card = get_oldest_and_youngest(data)
        print(f"Самый старый человек: \nВозраст: {oldest} \nАнкета: \n{oldest_card}")
        print(f"Самый молодой человек: \nВозраст: {youngest} \nАнкета: \n{youngest_card}")
    except FileNotFoundError:
        print("Ошибка: ", "Файл не найден")
    except (OSError, ValueError) as error:
        print("Ошибка: ", error)


if __name__ == "__main__":
    main()