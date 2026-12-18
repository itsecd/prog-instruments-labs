"""Image downloader for snake images grouped by color, with structured logging.

Downloads from 50 to 1000 (currently 10 to 100 for speed) images using
the "snake" keyword via icrawler. The user specifies several colors from
the allowed list. The number of images per color is random but at least 1.

Creates a CSV annotation containing absolute and relative paths for each file.

Provides ImageIterator over file paths using either an annotation file
or a folder path as constructor parameter.

Project-specific parameters, output folder and annotation file path must be
passed via command-line arguments.
"""

import argparse
import csv
import json
import logging
import logging.config
import os
import random
from pathlib import Path

from icrawler.builtin import BingImageCrawler

ALLOWED_COLORS = [
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "black",
    "white",
]

DEFAULT_AUDIT_FIELDS = {
    "user_id": 0,
    "key_id": 0,
    "ext_params": "",
}


class AuditAdapter(logging.LoggerAdapter):
    """LoggerAdapter injecting default audit fields per lecture recipe."""

    def process(self, msg, kwargs):
        extra_fields = {}
        for key in ("user_id", "key_id", "ext_params"):
            extra_fields[key] = kwargs.pop(key, self.extra[key])
        kwargs["extra"] = extra_fields
        return msg, kwargs


logger = logging.getLogger("snake")
_raw_audit_logger = logging.getLogger("snake.audit")
audit_logger = AuditAdapter(_raw_audit_logger, DEFAULT_AUDIT_FIELDS)


def configure_logging(log_level: str = "INFO") -> None:
    """Loads JSON logging configuration and applies console log level."""
    config_path = Path(__file__).with_name("logging_config.json")
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    base_dir = Path(__file__).parent
    for handler_cfg in config.get("handlers", {}).values():
        filename = handler_cfg.get("filename")
        if filename and not os.path.isabs(filename):
            handler_cfg["filename"] = str(base_dir / filename)

    logging.config.dictConfig(config)

    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    for handler in logger.handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(numeric_level)

    logger.debug(
        "Logging configured via %s; console level=%s",
        config_path.name,
        log_level.upper(),
    )


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download snake images grouped by color"
    )
    parser.add_argument(
        "-c",
        "--colors",
        nargs="+",
        required=True,
        help=f"Colors to use: {', '.join(ALLOWED_COLORS)}",
    )
    parser.add_argument(
        "-t",
        "--total_count",
        type=int,
        required=True,
        help="Total number of images (10-100)",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=str,
        default="snake_images",
        help="Directory to save downloaded images",
    )
    parser.add_argument(
        "-a",
        "--annotation",
        type=str,
        default="annotation.csv",
        help="CSV annotation file path",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Console logging level (default: INFO)",
    )
    return parser.parse_args()


def normal_colors(colors: list[str]) -> list[str]:
    """Validates and normalizes user-provided color names."""
    logger.debug("Normalizing color list: %s", colors)

    norm_colors = []
    notnorm_colors = []

    for color in colors:
        cleaned_color = color.strip().lower()
        if cleaned_color in ALLOWED_COLORS:
            norm_colors.append(cleaned_color)
            logger.debug("Color '%s' normalized to '%s'", color, cleaned_color)
        else:
            notnorm_colors.append(color)

    if notnorm_colors:
        allowed = ", ".join(ALLOWED_COLORS)
        logger.error(
            "Invalid colors provided: %s. Allowed colors: %s",
            notnorm_colors,
            allowed,
        )
        audit_logger.info(
            "VALIDATION_ERROR",
            ext_params={"reason": "invalid_colors", "invalid": notnorm_colors},
        )
        raise ValueError(
            f"Unknown colors: {notnorm_colors}. Allowed colors: {allowed}"
        )

    logger.debug("Normalized colors: %s", norm_colors)
    return norm_colors


def download_colorful_snakes(
    colors: list[str], total_count: int, output_dir: str
) -> None:
    """Downloads snake images for the requested colors into output_dir."""
    logger.info(
        "Starting image download: colors=%s, total_count=%d, output_dir='%s'",
        colors,
        total_count,
        output_dir,
    )
    audit_logger.info(
        "DOWNLOAD_STARTED",
        ext_params={
            "colors": colors,
            "total_count": total_count,
            "output_dir": output_dir,
        },
    )

    if not 10 <= total_count <= 100:
        logger.error(
            "Invalid total_count=%d: expected value between 10 and 100",
            total_count,
        )
        audit_logger.info(
            "VALIDATION_ERROR",
            ext_params={
                "reason": "invalid_total_count",
                "total_count": total_count,
            },
        )
        raise ValueError("Total count must be between 10 and 100")

    colors = normal_colors(colors)

    os.makedirs(output_dir, exist_ok=True)
    abs_output_dir = os.path.abspath(output_dir)
    logger.info("Output directory ready: %s", abs_output_dir)

    counts = [1] * len(colors)
    for _ in range(total_count - len(colors)):
        counts[random.randint(0, len(colors) - 1)] += 1

    distribution = dict(zip(colors, counts, strict=True))
    logger.info("Planned image count distribution: %s", distribution)

    for color, count in zip(colors, counts, strict=True):
        color_dir = os.path.join(output_dir, color)
        os.makedirs(color_dir, exist_ok=True)

        logger.info(
            "Starting download for color='%s': count=%d, target_dir='%s'",
            color,
            count,
            color_dir,
        )

        crawler = BingImageCrawler(storage={"root_dir": color_dir})
        logger.info(
            "Starting BingImageCrawler crawl: keyword='snake %s', max_num=%d",
            color,
            count,
        )
        crawler.crawl(keyword=f"snake {color}", max_num=count)
        logger.info("Completed download for color='%s'", color)
        audit_logger.info(
            "COLOR_DOWNLOAD_COMPLETED",
            ext_params={"color": color, "count": count, "dir": color_dir},
        )


def create_annotation(output_dir: str, annotation_file: str) -> None:
    """Creates a CSV annotation with absolute and relative image paths."""
    logger.info(
        "Creating CSV annotation: output_dir='%s', annotation_file='%s'",
        output_dir,
        annotation_file,
    )

    image_paths = []
    for root, _dirs, files in os.walk(output_dir):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                abs_path = os.path.abspath(os.path.join(root, file))
                rel_path = os.path.relpath(os.path.join(root, file))
                image_paths.append([abs_path, rel_path])

    logger.info("Found %d image files in '%s'", len(image_paths), output_dir)

    data = [["Absolute path", "Relative path"], *image_paths]

    with open(annotation_file, "w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerows(data)

    logger.info(
        "CSV annotation saved: file='%s', records=%d",
        annotation_file,
        len(image_paths),
    )
    audit_logger.info(
        "ANNOTATION_CREATED",
        ext_params={
            "annotation_file": annotation_file,
            "records": len(image_paths),
        },
    )


class ImageIterator:
    """Iterator over file paths from a CSV annotation."""

    def __init__(self, annotation_file: str):
        self.annotation_file = annotation_file
        self.data: list[list[str]] = []
        self.index = 0
        logger.debug(
            "Initialized ImageIterator for annotation_file='%s'",
            annotation_file,
        )

    def __iter__(self):
        logger.debug("Loading annotation file='%s'", self.annotation_file)
        if os.path.exists(self.annotation_file):
            with open(self.annotation_file, encoding="utf-8-sig") as file:
                reader = csv.reader(file)
                next(reader)
                self.data = [row for row in reader]
            logger.debug(
                "Loaded %d records from annotation_file='%s'",
                len(self.data),
                self.annotation_file,
            )
        else:
            logger.warning(
                "Annotation file='%s' does not exist; iterator will be empty",
                self.annotation_file,
            )
        self.index = 0
        return self

    def __next__(self):
        if self.index < len(self.data):
            result = self.data[self.index]
            self.index += 1
            logger.debug(
                "Yielding record %d/%d from '%s': abs_path='%s', rel_path='%s'",
                self.index,
                len(self.data),
                self.annotation_file,
                result[0],
                result[1],
            )
            return result
        logger.debug(
            "Iteration finished for annotation_file='%s': total records=%d",
            self.annotation_file,
            len(self.data),
        )
        raise StopIteration


def main() -> None:
    args = parse_arguments()
    configure_logging(args.log_level)

    logger.info("Application started")
    logger.info(
        "CLI arguments: colors=%s, total_count=%d, output_dir='%s', "
        "annotation='%s', log_level='%s'",
        args.colors,
        args.total_count,
        args.output_dir,
        args.annotation,
        args.log_level,
    )
    audit_logger.info(
        "APP_STARTED",
        ext_params={
            "colors": args.colors,
            "total_count": args.total_count,
            "output_dir": args.output_dir,
            "annotation": args.annotation,
        },
    )

    try:
        download_colorful_snakes(args.colors, args.total_count, args.output_dir)
        create_annotation(args.output_dir, args.annotation)

        logger.info("Starting iterator demonstration for '%s'", args.annotation)
        iterator = ImageIterator(args.annotation)

        processed = 0
        for i, (_abs_path, rel_path) in enumerate(iterator):
            logger.debug(
                "Iterator item %d: %s",
                i + 1,
                os.path.basename(rel_path),
            )
            processed += 1

        logger.info(
            "Iterator demonstration completed: processed %d records from '%s'",
            processed,
            args.annotation,
        )
        logger.info("All images downloaded successfully")
        audit_logger.info(
            "APP_COMPLETED",
            user_id="cli_user",
            key_id=1,
            ext_params={"processed_records": processed},
        )
    except ValueError as exc:
        logger.debug("Handled validation error in main: %s", exc)
    except Exception:
        logger.exception("Unexpected error during application execution")
        audit_logger.info(
            "APP_FAILED",
            ext_params={"error": "unexpected_exception"},
        )


if __name__ == "__main__":
    main()