"""Resolve image pixel sizes, needed by formats (YOLO) that store normalised coordinates."""

from __future__ import annotations

import csv
from pathlib import Path

from annoconv.model import FormatError

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp")


def read_sizes_csv(path: str | Path) -> dict[str, tuple[int, int]]:
    """Read a CSV with header ``file_name,width,height`` into ``{file_name: (w, h)}``."""
    sizes: dict[str, tuple[int, int]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"file_name", "width", "height"}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise FormatError(
                f"{path}: sizes CSV needs a header with columns file_name,width,height"
            )
        for lineno, row in enumerate(reader, start=2):
            try:
                sizes[row["file_name"].strip()] = (int(row["width"]), int(row["height"]))
            except (TypeError, ValueError) as exc:
                raise FormatError(f"{path}:{lineno}: invalid width/height") from exc
    return sizes


def scan_image_sizes(images_dir: str | Path) -> dict[str, tuple[int, int]]:
    """Read the size of every image in ``images_dir`` with Pillow (header only, fast)."""
    from PIL import Image

    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FormatError(f"{images_dir}: images directory not found")
    sizes: dict[str, tuple[int, int]] = {}
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file():
            with Image.open(p) as im:
                sizes[p.name] = im.size
    return sizes


def resolve_sizes(
    images_dir: str | Path | None = None, sizes_csv: str | Path | None = None
) -> dict[str, tuple[int, int]]:
    """Return image sizes from a CSV (preferred, no image I/O) or by scanning a directory."""
    if sizes_csv is not None:
        return read_sizes_csv(sizes_csv)
    if images_dir is not None:
        return scan_image_sizes(images_dir)
    raise FormatError("image sizes are required: pass an images directory or a sizes CSV")
