"""Format-independent internal representation of a detection dataset.

Every reader produces a :class:`Dataset` and every writer consumes one. Boxes are
always stored in absolute pixel coordinates as ``(xmin, ymin, xmax, ymax)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


class FormatError(ValueError):
    """Raised when an annotation file cannot be parsed."""


@dataclass
class Box:
    """A single bounding box in absolute pixel xyxy coordinates.

    ``class_id`` indexes into :attr:`Dataset.classes`. Readers may produce boxes whose
    ``class_id`` is out of range (or ``-1`` for an unknown class name); ``name`` keeps the
    original label in that case so validation can report it.
    """

    class_id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    name: str | None = None

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.height, 0.0)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.xmin, self.ymin, self.xmax, self.ymax)


@dataclass
class ImageAnnotation:
    """All boxes belonging to one image, plus the image's pixel size."""

    file_name: str
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return Path(self.file_name).stem


@dataclass
class Dataset:
    """A list of annotated images and the ordered list of class names."""

    images: list[ImageAnnotation] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)

    def class_name(self, class_id: int) -> str:
        if 0 <= class_id < len(self.classes):
            return self.classes[class_id]
        return f"unknown_{class_id}"

    @property
    def num_boxes(self) -> int:
        return sum(len(img.boxes) for img in self.images)


def read_classes(path: str | Path) -> list[str]:
    """Read a ``classes.txt`` file: one class name per line, blank lines ignored."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def write_classes(classes: list[str], path: str | Path) -> None:
    Path(path).write_text("".join(f"{c}\n" for c in classes), encoding="utf-8")


def clean_number(value: float, ndigits: int = 4) -> int | float:
    """Round ``value`` for output, returning an ``int`` when it is integral."""
    rounded = round(float(value), ndigits)
    return int(rounded) if rounded.is_integer() else rounded


def resolve_class(name: str, classes: list[str], fixed: bool) -> int:
    """Map a class name to its index, appending it when ``classes`` is not fixed.

    Returns ``-1`` for a name that is missing from a fixed class list.
    """
    if name in classes:
        return classes.index(name)
    if fixed:
        return -1
    classes.append(name)
    return len(classes) - 1
