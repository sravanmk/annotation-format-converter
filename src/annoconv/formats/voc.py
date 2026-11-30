"""Pascal VOC xml format.

One ``<stem>.xml`` per image containing ``<size>`` and one ``<object>`` per box with
``<bndbox>`` ``xmin/ymin/xmax/ymax`` in absolute pixels. Coordinates are read and
written as-is (no +/-1 shift for VOC's historical 1-based convention).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from annoconv.model import (
    Box,
    Dataset,
    FormatError,
    ImageAnnotation,
    clean_number,
    resolve_class,
)


def _text(parent: ET.Element, tag: str, path: Path) -> str:
    el = parent.find(tag)
    if el is None or el.text is None:
        raise FormatError(f"{path}: missing <{tag}>")
    return el.text.strip()


def _num(parent: ET.Element, tag: str, path: Path) -> float:
    value = _text(parent, tag, path)
    try:
        return float(value)
    except ValueError as exc:
        raise FormatError(f"{path}: <{tag}> is not a number: {value!r}") from exc


def read_file(path: Path, classes: list[str], fixed: bool) -> ImageAnnotation:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise FormatError(f"{path}: invalid xml ({exc})") from exc
    file_el = root.find("filename")
    file_name = file_el.text.strip() if file_el is not None and file_el.text else f"{path.stem}.jpg"
    size = root.find("size")
    if size is None:
        raise FormatError(f"{path}: missing <size>")
    image = ImageAnnotation(
        file_name=file_name,
        width=int(_num(size, "width", path)),
        height=int(_num(size, "height", path)),
    )
    for obj in root.findall("object"):
        name = _text(obj, "name", path)
        bnd = obj.find("bndbox")
        if bnd is None:
            raise FormatError(f"{path}: object {name!r} has no <bndbox>")
        class_id = resolve_class(name, classes, fixed)
        image.boxes.append(
            Box(
                class_id,
                _num(bnd, "xmin", path),
                _num(bnd, "ymin", path),
                _num(bnd, "xmax", path),
                _num(bnd, "ymax", path),
                name=name if class_id < 0 else None,
            )
        )
    return image


def read(labels_dir: str | Path, classes: list[str] | None = None) -> Dataset:
    """Read every ``*.xml`` in ``labels_dir`` (sorted by name).

    Without ``classes`` the class list is built from names in order of first appearance.
    """
    labels_dir = Path(labels_dir)
    if not labels_dir.is_dir():
        raise FormatError(f"{labels_dir}: labels directory not found")
    fixed = classes is not None
    class_list = list(classes) if classes is not None else []
    images = [read_file(p, class_list, fixed) for p in sorted(labels_dir.glob("*.xml"))]
    return Dataset(images=images, classes=class_list)


def _sub(parent: ET.Element, tag: str, text: object) -> ET.Element:
    el = ET.SubElement(parent, tag)
    el.text = str(text)
    return el


def to_xml(image: ImageAnnotation, dataset: Dataset, folder: str = "images") -> ET.Element:
    root = ET.Element("annotation")
    _sub(root, "folder", folder)
    _sub(root, "filename", image.file_name)
    size = ET.SubElement(root, "size")
    _sub(size, "width", image.width)
    _sub(size, "height", image.height)
    _sub(size, "depth", 3)
    _sub(root, "segmented", 0)
    for b in image.boxes:
        obj = ET.SubElement(root, "object")
        _sub(obj, "name", b.name if b.class_id < 0 and b.name else dataset.class_name(b.class_id))
        _sub(obj, "pose", "Unspecified")
        _sub(obj, "truncated", 0)
        _sub(obj, "difficult", 0)
        bnd = ET.SubElement(obj, "bndbox")
        for tag, value in zip(("xmin", "ymin", "xmax", "ymax"), b.as_tuple(), strict=True):
            _sub(bnd, tag, clean_number(value))
    return root


def write(dataset: Dataset, out_dir: str | Path) -> None:
    """Write one ``<stem>.xml`` per image into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for image in dataset.images:
        tree = ET.ElementTree(to_xml(image, dataset))
        ET.indent(tree)
        tree.write(out_dir / f"{image.stem}.xml", encoding="utf-8", xml_declaration=False)
