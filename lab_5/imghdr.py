"""Recognize image file formats based on their first few bytes.

Based on CPython 3.12, Lib/imghdr.py (see LICENSE-CPython.txt).
https://github.com/python/cpython/blob/3.12/Lib/imghdr.py
Changes: added logging and scan statistics, updated the command-line
interface and removed the CPython-specific deprecation warning.
"""

import argparse
import logging
import stat
from collections import Counter
from logging.handlers import RotatingFileHandler
from os import PathLike
from pathlib import Path

logger = logging.getLogger(__name__)
LOG_DIR = Path(__file__).resolve().parent / "logs"


def setup_logging():
    """Show scan results in the console and keep details in a rotating log."""
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if logger.handlers:
        return

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    logger.addHandler(console)

    try:
        LOG_DIR.mkdir(exist_ok=True)
        log_file = RotatingFileHandler(
            LOG_DIR / "image_check.log", maxBytes=1_048_576,
            backupCount=3, encoding="utf-8"
        )
    except OSError as error:
        logger.warning("Cannot open log file, using console only: %s", error)
        return

    log_file.setLevel(logging.DEBUG)
    log_file.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | "
        "%(funcName)s | %(message)s"
    ))
    logger.addHandler(log_file)


def what(file, h=None):
    """Return the type of image contained in a file or byte stream."""
    if h is None:
        if isinstance(file, (str, PathLike)):
            with open(file, "rb") as stream:
                h = stream.read(32)
        else:
            location = file.tell()
            h = file.read(32)
            file.seek(location)

    logger.debug("Checking image header: source=%r, bytes=%d", file, len(h))
    for test in TESTS:
        result = test(h)
        if result:
            return result
    return None


def test_jpeg(h):
    """Test for JPEG data with JFIF or Exif markers; and raw JPEG."""
    if h[6:10] in (b'JFIF', b'Exif'):
        return 'jpeg'
    elif h[:4] == b'\xff\xd8\xff\xdb':
        return 'jpeg'


def test_png(h):
    """Verify if the image is a PNG."""
    if h.startswith(b'\211PNG\r\n\032\n'):
        return 'png'


def test_gif(h):
    """Verify if the image is a GIF ('87 or '89 variants)."""
    if h[:6] in (b'GIF87a', b'GIF89a'):
        return 'gif'


def test_tiff(h):
    """Check for TIFF in either byte order."""
    if h[:2] in (b'MM', b'II'):
        return 'tiff'


def test_rgb(h):
    """Test for the SGI image library."""
    if h.startswith(b'\001\332'):
        return 'rgb'


def test_pbm(h):
    """Verify if the image is a PBM (portable bitmap)."""
    if (len(h) >= 3 and h[0] == ord(b'P') and h[1] in b'14'
            and h[2] in b' \t\n\r'):
        return 'pbm'


def test_pgm(h):
    """Verify if the image is a PGM (portable graymap)."""
    if (len(h) >= 3 and h[0] == ord(b'P') and h[1] in b'25'
            and h[2] in b' \t\n\r'):
        return 'pgm'


def test_ppm(h):
    """Verify if the image is a PPM (portable pixmap)."""
    if (len(h) >= 3 and h[0] == ord(b'P') and h[1] in b'36'
            and h[2] in b' \t\n\r'):
        return 'ppm'


def test_rast(h):
    """Test for a Sun raster file."""
    if h.startswith(b'\x59\xA6\x6A\x95'):
        return 'rast'


def test_xbm(h):
    """Verify if the image is a X bitmap (X10 or X11)."""
    if h.startswith(b'#define '):
        return 'xbm'


def test_bmp(h):
    """Verify if the image is a BMP file."""
    if h.startswith(b'BM'):
        return 'bmp'


def test_webp(h):
    """Verify if the image is a WebP."""
    if h.startswith(b'RIFF') and h[8:12] == b'WEBP':
        return 'webp'


def test_exr(h):
    """Verify if the image is an OpenEXR file."""
    if h.startswith(b'\x76\x2f\x31\x01'):
        return 'exr'


TESTS = (
    test_jpeg, test_png, test_gif, test_tiff, test_rgb,
    test_pbm, test_pgm, test_ppm, test_rast, test_xbm,
    test_bmp, test_webp, test_exr,
)


def scan(path, recursive, stats, top_level=True):
    """Inspect one path and continue with other files after a read error."""
    try:
        mode = path.stat().st_mode
        if stat.S_ISDIR(mode):
            if not top_level and (not recursive or path.is_symlink()):
                logger.debug("Skipping subdirectory: %r", str(path))
                return
            logger.info("Scanning directory: %r", str(path))
            for child in sorted(path.iterdir()):
                if child.name.startswith(".") or child.absolute() == LOG_DIR:
                    continue
                scan(child, recursive, stats, top_level=False)
            return

        if not stat.S_ISREG(mode):
            logger.debug("Skipping special file: %r", str(path))
            return
        image_type = what(path)
    except OSError as error:
        stats["errors"] += 1
        logger.error("Cannot read %r: %s", str(path), error.strerror or error)
        return

    if image_type:
        stats["recognized"] += 1
        logger.info("Image recognized: file=%r, format=%s",
                    str(path), image_type)
    else:
        stats["unknown"] += 1
        logger.warning("Unknown image format: file=%r", str(path))


def main():
    parser = argparse.ArgumentParser(description="Identify images by header.")
    parser.add_argument("paths", type=Path, nargs="*", default=[Path(".")])
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="include subdirectories")
    args = parser.parse_args()
    setup_logging()
    stats = Counter()
    logger.info("Scan started: paths=%d, recursive=%s", len(args.paths),
                args.recursive)
    try:
        for path in args.paths:
            scan(path, args.recursive, stats)
    except KeyboardInterrupt:
        logger.warning("Scan interrupted by user")
        return 130
    except Exception:
        logger.exception("Scan aborted due to an unexpected error")
        return 1

    logger.info("Scan finished: recognized=%d, unknown=%d, errors=%d",
                stats["recognized"], stats["unknown"], stats["errors"])
    return 1 if stats["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
