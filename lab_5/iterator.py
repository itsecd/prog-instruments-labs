import csv
from pathlib import Path
import time
from collections.abc import Iterator

from loguru import logger

log = logger.bind(component="iterator")


class ImageIterator:
    """
    Simple iterator to read CSV annotations and return image paths.
    """

    def __init__(self, annotation_path: str) -> None:
        """
        Constructor.
        """
        self.annotation_path = annotation_path
        self.paths: list[str] = []
        self.counter = 0

        started = time.perf_counter()
        skipped_empty = 0
        log.debug("Loading annotation CSV from '{}'", self.annotation_path)

        annotation_dir = Path(self.annotation_path).resolve().parent
        fallback_count = 0

        try:
            with open(self.annotation_path, mode="r", encoding="utf-8") as file:
                reader = csv.reader(file)
                next(reader, None)
                for row in reader:
                    if not row or not row[0].strip():
                        skipped_empty += 1
                        continue

                    candidate_path = Path(row[0].strip())
                    if not candidate_path.exists() and len(row) > 1 and row[1].strip():
                        candidate_path = annotation_dir / row[1].strip()
                        fallback_count += 1

                    self.paths.append(str(candidate_path))
        except FileNotFoundError as exc:
            log.error("CSV annotation file not found: '{}'", self.annotation_path)
            raise FileNotFoundError(
                f"No CSV file by path: {self.annotation_path}"
            ) from exc
        except Exception as exc:
            log.exception(
                "Unexpected error while reading CSV file '{}'",
                self.annotation_path,
            )
            raise Exception(f"Error while working with CSV file: {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        log.info(
            "Loaded annotation file '{}': images={}, skipped_empty={}, duration_ms={:.2f}",
            self.annotation_path,
            len(self.paths),
            skipped_empty,
            elapsed_ms,
        )

        if not self.paths:
            log.warning(
                "Annotation file '{}' contains no valid image paths",
                self.annotation_path,
            )

    def __iter__(self) -> Iterator[str]:
        """
        Returns the iterator object itself.
        """
        return self

    def __next__(self) -> str:
        """
        Returns the next path from the list.
        """
        if self.counter < len(self.paths):
            path = self.paths[self.counter]
            self.counter += 1
            log.debug(
                "Providing image {}/{}: '{}'",
                self.counter,
                len(self.paths),
                path,
            )
            return path

        log.info(
            "Reached end of dataset '{}' (processed={})",
            self.annotation_path,
            len(self.paths),
        )
        raise StopIteration