import re

from checksum import calculate_checksum, serialize_result


def main(filename: str) -> None:
    invalid_rows = []

    MEGA_REGEX = re.compile(
        r"^\"[+]7?-[(][0-9]{3}[)]-[0-9]{3}-[0-9]{2}-[0-9]{2}\";" \
        r"\"[0-9][.][0-9]{2}\";" \
        r"\"[0-9]{11}\";" \
        r"\"[0-9]{2}-[0-9]{2}/[0-9]{2}\";" \
        r"\"[a-zA-Zа-яА-Я- ]+\";" \
        r"\"-?([0-9]|[1-9][0-9]|1[0-8][0-9])[.][0-9]{1,6}\";" \
        r"\"(O|A|B|AB)[+\u2212]\";" \
        r"\"[0-9]{4}-[0-9]{4}\";" \
        r"\"[a-z]{2,3}(-[a-zA-Z]+){0,2}\";" \
        r"\"[0-9]{4}-(0[1-9]|1[0-2])-([0-2][0-9]|3[0-1])\"\n$"
    )

    with open(filename, encoding="utf-16") as f:
        f.readline()

        for i, row in enumerate(f.readlines()):
            if not MEGA_REGEX.match(row):
                invalid_rows.append(i)

    print("Найдено неверных записей:", len(invalid_rows))
    print("Контрольная сумма:", checksum := calculate_checksum(invalid_rows))
    serialize_result(4, checksum)


if __name__ == "__main__":
    main("./4.csv")