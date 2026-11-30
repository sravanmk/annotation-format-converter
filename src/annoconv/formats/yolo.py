"""YOLO (Darknet / Ultralytics) txt format.

One ``<stem>.txt`` per image, one line per box::

    <class_id> <x_center> <y_center> <width> <height>

All four coordinates are normalised to ``[0, 1]`` by the image width / height, so the
image size must come from elsewhere (the image files or a sizes CSV).
"""

from __future__ import annotations

from pathlib import Path

from annoconv.model import Box, Dataset, FormatError, ImageAnnotation, write_classes

PRECISION = 6


def parse_label_file(path: Path, width: int, height: int) -> list[Box]:
    boxes: list[Box] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 5:
            raise FormatError(f"{path}:{lineno}: expected 5 values, got {len(parts)}")
        try:
            class_id = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
        except ValueError as exc:
            raise FormatError(f"{path}:{lineno}: non-numeric value in {line!r}") from exc
        boxes.append(
            Box(
                class_id=class_id,
                xmin=(cx - bw / 2) * width,
                ymin=(cy - bh / 2) * height,
                xmax=(cx + bw / 2) * width,
                ymax=(cy + bh / 2) * height,
            )
        )
    return boxes


def read(
    labels_dir: str | Path,
    sizes: dict[str, tuple[int, int]],
    classes: list[str],
) -> Dataset:
    """Read YOLO labels for every image listed in ``sizes``.

    Images without a label file are kept with no boxes (YOLO's convention for
    background images). Label files without a matching image raise ``FormatError``.
    """
    labels_dir = Path(labels_dir)
    if not labels_dir.is_dir():
        raise FormatError(f"{labels_dir}: labels directory not found")

    by_stem = {Path(name).stem: name for name in sizes}
    for txt in labels_dir.glob("*.txt"):
        if txt.name != "classes.txt" and txt.stem not in by_stem:
            raise FormatError(f"{txt}: no image with stem {txt.stem!r} found")

    images = []
    for name in sorted(sizes):
        w, h = sizes[name]
        label_path = labels_dir / f"{Path(name).stem}.txt"
        boxes = parse_label_file(label_path, w, h) if label_path.exists() else []
        images.append(ImageAnnotation(file_name=name, width=w, height=h, boxes=boxes))
    return Dataset(images=images, classes=list(classes))


def _fmt(value: float) -> str:
    text = f"{value:.{PRECISION}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def write(dataset: Dataset, out_dir: str | Path) -> None:
    """Write one ``<stem>.txt`` per image plus ``classes.txt`` into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for img in dataset.images:
        lines = []
        for b in img.boxes:
            cx = (b.xmin + b.xmax) / 2 / img.width
            cy = (b.ymin + b.ymax) / 2 / img.height
            bw = b.width / img.width
            bh = b.height / img.height
            lines.append(" ".join([str(b.class_id), _fmt(cx), _fmt(cy), _fmt(bw), _fmt(bh)]))
        (out_dir / f"{img.stem}.txt").write_text(
            "".join(f"{line}\n" for line in lines), encoding="utf-8"
        )
    write_classes(dataset.classes, out_dir / "classes.txt")
