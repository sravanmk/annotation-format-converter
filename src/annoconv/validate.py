"""Sanity checks that run on the internal model, so they work for every format."""

from __future__ import annotations

from dataclasses import dataclass

from annoconv.model import Box, Dataset

# Slack (in pixels) before a coordinate counts as outside the image; absorbs the
# rounding introduced by normalised formats such as YOLO.
TOLERANCE = 0.01


@dataclass(frozen=True)
class Issue:
    severity: str  # "error" or "warning"
    file_name: str
    message: str

    def __str__(self) -> str:
        return f"{self.severity.upper():<7} {self.file_name}: {self.message}"


def _fmt_box(b: Box) -> str:
    return "[" + ", ".join(f"{v:g}" for v in b.as_tuple()) + "]"


def validate(
    dataset: Dataset,
    actual_sizes: dict[str, tuple[int, int]] | None = None,
    tolerance: float = TOLERANCE,
) -> list[Issue]:
    """Return every problem found in ``dataset``.

    Checks: non-positive image sizes, unknown class ids/names, empty (zero or negative
    area) boxes, boxes extending outside the image, and exact duplicate boxes. When
    ``actual_sizes`` (from the real image files) is given, also reports missing images
    and size mismatches.
    """
    issues: list[Issue] = []
    n_classes = len(dataset.classes)
    for img in dataset.images:
        fn = img.file_name

        def add(severity: str, message: str, fn: str = fn) -> None:
            issues.append(Issue(severity, fn, message))

        if actual_sizes is not None:
            if fn not in actual_sizes:
                add("error", "image file not found in images directory")
            elif actual_sizes[fn] != (img.width, img.height):
                aw, ah = actual_sizes[fn]
                add("error", f"size {img.width}x{img.height} in labels but image is {aw}x{ah}")

        if img.width <= 0 or img.height <= 0:
            add("error", f"invalid image size {img.width}x{img.height}")
            continue

        seen: set[tuple] = set()
        for i, b in enumerate(img.boxes):
            where = f"box #{i} {_fmt_box(b)}"
            if not 0 <= b.class_id < n_classes:
                label = f"class {b.name!r}" if b.name else f"class id {b.class_id}"
                add("error", f"{where}: unknown {label} ({n_classes} classes defined)")
            if b.width <= 0 or b.height <= 0:
                add("error", f"{where}: empty box (width {b.width:g}, height {b.height:g})")
            if (
                b.xmin < -tolerance
                or b.ymin < -tolerance
                or b.xmax > img.width + tolerance
                or b.ymax > img.height + tolerance
            ):
                add("error", f"{where}: outside image {img.width}x{img.height}")
            key = (b.class_id, *(round(v, 3) for v in b.as_tuple()))
            if key in seen:
                add("warning", f"{where}: duplicate box")
            seen.add(key)
    return issues


def count(issues: list[Issue], severity: str) -> int:
    return sum(1 for i in issues if i.severity == severity)
