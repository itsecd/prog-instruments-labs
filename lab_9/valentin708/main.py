"""Select questionnaires according to the YAML configuration."""

import argparse
import re
from collections.abc import Iterable
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

RECORD_HEADER = re.compile(r"\d+\)")
OUTPUT_FILE = "filtered_forms.txt"
CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_GENDERS = ("Ж", "ж", "Женский", "женский")


def load_config(environment: str) -> DictConfig:
    """Merge the common configuration with the selected environment."""
    base = OmegaConf.load(CONFIG_DIR / "base.yaml")
    override = OmegaConf.load(CONFIG_DIR / f"{environment}.yaml")
    return OmegaConf.merge(base, override)


def is_name_correct(name: str, prefix: str = "А") -> bool:
    """Check that the name starts with the configured Cyrillic prefix."""
    return re.fullmatch(rf"{re.escape(prefix)}[а-яё]*", name) is not None


def is_female(gender: str, allowed_genders: Iterable[str] = DEFAULT_GENDERS) -> bool:
    """Recognize the configured female gender values."""
    return gender in allowed_genders


def parse_fields(form: list[str]) -> dict[str, str]:
    """Extract questionnaire values by field name, not by line position."""
    fields: dict[str, str] = {}
    for line in form:
        label, separator, value = line.partition(":")
        if separator:
            fields[label.strip()] = value.strip()
    return fields


def form_is_correct(
    form: list[str],
    prefix: str = "А",
    allowed_genders: Iterable[str] = DEFAULT_GENDERS,
) -> bool:
    """Check whether a questionnaire matches the selection criteria."""
    fields = parse_fields(form)
    return is_name_correct(fields.get("Имя", ""), prefix) and is_female(
        fields.get("Пол", ""), allowed_genders
    )


def parse_forms(lines: Iterable[str]) -> list[list[str]]:
    """Group field lines by numbered questionnaire headings."""
    forms: list[list[str]] = []
    current: list[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if RECORD_HEADER.fullmatch(line):
            if current:
                forms.append(current)
            current = []
        elif ":" in line:
            current.append(line)

    if current:
        forms.append(current)
    return forms


def read_forms(filename: str) -> list[list[str]]:
    """Read the source file without mixing file I/O and record parsing."""
    with open(filename, encoding="utf-8") as source:
        return parse_forms(source)


def select_forms(
    forms: Iterable[list[str]],
    prefix: str = "А",
    allowed_genders: Iterable[str] = DEFAULT_GENDERS,
) -> list[list[str]]:
    """Select questionnaires that satisfy the configured requirements."""
    return [form for form in forms if form_is_correct(form, prefix, allowed_genders)]


def save_forms(forms: Iterable[list[str]], path: str = OUTPUT_FILE) -> None:
    """Save the selected questionnaires in the original text format."""
    with open(path, "w", encoding="utf-8") as destination:
        for form in forms:
            destination.write("\n".join(form) + "\n\n")


def process_file(
    source_path: str,
    output_path: str = OUTPUT_FILE,
    prefix: str = "А",
    allowed_genders: Iterable[str] = DEFAULT_GENDERS,
) -> int:
    """Read, filter and save questionnaires; return the number selected."""
    selected = select_forms(read_forms(source_path), prefix, allowed_genders)
    save_forms(selected, output_path)
    return len(selected)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", nargs="?", help="Path to the questionnaire text file")
    parser.add_argument("-o", "--output", help="Path for selected questionnaires")
    parser.add_argument("--env", choices=("dev", "prod"), default="dev")
    args = parser.parse_args(argv)

    config = load_config(args.env)
    filename = args.filename or config.paths.input
    output = args.output or config.paths.output
    print(process_file(filename, output, config.filters.name_prefix, config.filters.allowed_genders))


if __name__ == "__main__":
    main()
