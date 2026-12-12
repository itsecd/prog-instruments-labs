import re

_WHITESPACE_RE = re.compile(r"\s+")

def normalise_field(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value.strip().lower())

def transform_record(record: dict) -> dict:
    return {k: normalise_field(str(v)) for k, v in record.items()}

def process_records(records: list[dict]) -> list[dict]:
    return [transform_record(r) for r in records]

if __name__ == "__main__":
    records = [{"name": "  Alice   Smith  ", "city": " New   York "} for _ in range(20000)]
    result = process_records(records)
    print(result[0])