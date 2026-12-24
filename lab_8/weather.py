import argparse
import asyncio
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import aiohttp

ENDPOINT = "https://api.open-meteo.com/v1/forecast"
FIELDS = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m")
MAX_CITIES = 100


@dataclass(frozen=True)
class City:
    name: str
    latitude: float
    longitude: float


def read_cities(path: Path) -> list[City]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != ["city", "latitude", "longitude"]:
            raise ValueError("Нужны столбцы city,latitude,longitude")
        cities = []
        for row in reader:
            if len(cities) == MAX_CITIES:
                raise ValueError(f"Допустимо не более {MAX_CITIES} городов")
            try:
                name = row["city"].strip()
                latitude, longitude = float(row["latitude"]), float(row["longitude"])
                if (
                    None in row
                    or not name
                    or not (-90 <= latitude <= 90 and -180 <= longitude <= 180)
                ):
                    raise ValueError
            except (AttributeError, TypeError, ValueError):
                raise ValueError(
                    f"Некорректный город в строке {reader.line_num}"
                ) from None
            cities.append(City(name, latitude, longitude))
    if not cities:
        raise ValueError("В CSV нет городов")
    return cities


async def fetch_city(
    session: aiohttp.ClientSession,
    endpoint: str,
    city: City,
    slots: asyncio.Semaphore,
) -> dict:
    params = {
        "latitude": str(city.latitude),
        "longitude": str(city.longitude),
        "current": ",".join(FIELDS),
        "timezone": "UTC",
    }
    try:
        async with slots, session.get(endpoint, params=params) as response:
            response.raise_for_status()
            payload = await response.json()
        current = payload["current"]
        moment = current["time"]
        values = {field: current[field] for field in FIELDS}
        if not isinstance(moment, str) or any(
            value is not None
            and (type(value) not in (int, float) or not math.isfinite(value))
            for value in values.values()
        ):
            raise ValueError("неожиданный формат текущей погоды")
        return {"city": city.name, "time_utc": moment, **values}
    except TimeoutError:
        return {"city": city.name, "error": "истекло время ожидания"}
    except (aiohttp.ClientError, KeyError, TypeError, ValueError) as error:
        return {"city": city.name, "error": str(error)}


async def fetch_weather(
    cities: list[City], endpoint: str, parallel: int, timeout: float
) -> list[dict]:
    slots = asyncio.Semaphore(parallel)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout)
    ) as session:
        return await asyncio.gather(
            *(fetch_city(session, endpoint, city, slots) for city in cities)
        )


def run(
    source: Path, output: Path, endpoint: str, parallel: int, timeout: float
) -> int:
    cities = read_cities(source)
    if source.resolve() == output.resolve():
        raise ValueError("Пути к входному и выходному файлам должны различаться")
    if not 1 <= parallel <= 20 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Нужны параллельность от 1 до 20 и положительный таймаут")
    results = asyncio.run(fetch_weather(cities, endpoint, parallel, timeout))
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failures = sum("error" in result for result in results)
    print(f"Городов: {len(results)}, ошибок: {failures}. Результат: {output}")
    return int(failures == len(results))


def main() -> None:
    parser = argparse.ArgumentParser(description="Текущая погода по списку городов")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    try:
        status = run(args.source, args.output, ENDPOINT, args.parallel, args.timeout)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    raise SystemExit(status)


if __name__ == "__main__":
    main()
