"""Main module for Lab 2 Variant 21."""

import argparse

from omegaconf.errors import OmegaConfBaseException

from downloader import create_csv, download_files
from parser_module import collect_audio_links
from settings import load_settings


def main() -> None:
    """Program entry point."""
    parser = argparse.ArgumentParser(description="Lab 2 Variant 21")
    parser.add_argument("--profile", choices=["dev", "prod"], default="dev")
    parser.add_argument("--save_path")
    parser.add_argument("--csv_path")
    for option in ("count", "min_duration", "timeout", "chunk_size"):
        parser.add_argument("--" + option, type=int)
    overrides = vars(parser.parse_args())
    profile = overrides.pop("profile")
    try:
        args = load_settings(profile, overrides)
    except (ValueError, OmegaConfBaseException, OSError) as exc:
        parser.error(str(exc))
    links = collect_audio_links(args.min_duration, args.count, args.timeout)

    if not links:
        print("Подходящих файлов не найдено.")
        return

    if len(links) < args.count:
        print("Внимание: найдено меньше файлов, чем запрошено.")

    downloaded = download_files(links, args.save_path, args.timeout, args.chunk_size)
    create_csv(downloaded, args.csv_path)

    print("Готово.")


if __name__ == "__main__":
    main()
