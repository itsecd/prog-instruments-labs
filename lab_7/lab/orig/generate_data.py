import random
from pathlib import Path

surnames = [
    "Иванов", "Петров", "Сидоров", "Смирнов",
    "Кузнецов", "Попов", "Васильев", "Соколов",
    "Михайлов", "Новиков", "Федоров", "Морозов"
]

initials = ["А", "Б", "В", "Г", "Д", "Е", "И", "П", "С"]

other_lines = [
    "Отдел: Разработка Должность: инженер\n",
    "Отдел: Продажи Должность: менеджер\n",
    "Отдел: Аналитика Должность: специалист\n"
]


def generate_file(size_mb: int):
    rng = random.Random(42)
    filename = Path(f"data_{size_mb}mb.txt")
    target_size = size_mb * 1024 * 1024
    written = 0

    with open(filename, "w", encoding="utf-8", newline="") as file:
        while written < target_size:
            if rng.random() < 0.9:
                line = (
                    f"Фамилия: {rng.choice(surnames)} "
                    f"Имя: {rng.choice(initials)}\n"
                )
            else:
                line = rng.choice(other_lines)

            file.write(line)
            written += len(line.encode("utf-8"))

    print(f"{filename}: {filename.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    for size in (1, 10, 50):
        generate_file(size)
