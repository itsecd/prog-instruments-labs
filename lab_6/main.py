"""Compatibility entry point for the catalog parser."""

from catalog_parser.cli import main
from catalog_parser.export import write_csv
from catalog_parser.parser import clean_text, parse_catalog

__all__ = ["clean_text", "parse_catalog", "write_csv", "main"]


if __name__ == "__main__":
    main()
