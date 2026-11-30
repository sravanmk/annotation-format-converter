"""COCO detection json format.

A single json file with ``images``, ``annotations`` and ``categories``. Boxes are
``bbox: [x_min, y_min, width, height]`` in absolute pixels (top-left origin).
"""

from __future__ import annotations

import json
from pathlib import Path

from annoconv.model import (
    Box,
    Dataset,
    FormatError,
    ImageAnnotation,
    clean_number,
    resolve_class,
)


def read(path: str | Path, classes: list[str] | None = None) -> Dataset:
    """Read a COCO json file.

    If ``classes`` is given, categories are mapped onto it by name (unknown names get
    ``class_id = -1``). Otherwise the class list is the categories sorted by id.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FormatError(f"{path}: file not found") from exc
    except json.JSONDecodeError as exc:
        raise FormatError(f"{path}: invalid json ({exc})") from exc
    if not isinstance(data, dict) or "images" not in data:
        raise FormatError(f"{path}: not a COCO file (missing 'images')")

    fixed = classes is not None
    class_list: list[str] = list(classes) if classes is not None else []
    cat_to_class: dict[int, int] = {}
    cat_names: dict[int, str] = {}
    for cat in sorted(data.get("categories", []), key=lambda c: c["id"]):
        cat_names[cat["id"]] = cat["name"]
        cat_to_class[cat["id"]] = resolve_class(cat["name"], class_list, fixed)

    images: dict[int, ImageAnnotation] = {}
    for im in data["images"]:
        try:
            images[im["id"]] = ImageAnnotation(
                file_name=im["file_name"], width=int(im["width"]), height=int(im["height"])
            )
        except KeyError as exc:
            raise FormatError(f"{path}: image entry missing {exc}") from exc

    for idx, ann in enumerate(data.get("annotations", [])):
        try:
            image = images[ann["image_id"]]
        except KeyError as exc:
            raise FormatError(f"{path}: annotation #{idx} has unknown image_id") from exc
        try:
            x, y, w, h = (float(v) for v in ann["bbox"])
            cat_id = ann["category_id"]
        except (KeyError, TypeError, ValueError) as exc:
            raise FormatError(f"{path}: annotation #{idx} has an invalid bbox") from exc
        class_id = cat_to_class.get(cat_id, -1)
        name = None if class_id >= 0 else cat_names.get(cat_id, f"category_id={cat_id}")
        image.boxes.append(Box(class_id, x, y, x + w, y + h, name=name))

    return Dataset(images=list(images.values()), classes=class_list)


def to_dict(dataset: Dataset) -> dict:
    images, annotations = [], []
    ann_id = 1
    for image_id, img in enumerate(dataset.images, start=1):
        images.append(
            {"id": image_id, "file_name": img.file_name, "width": img.width, "height": img.height}
        )
        for b in img.boxes:
            bbox = [clean_number(v) for v in (b.xmin, b.ymin, b.width, b.height)]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": b.class_id + 1,
                    "bbox": bbox,
                    "area": clean_number(max(bbox[2], 0) * max(bbox[3], 0)),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    categories = [
        {"id": i + 1, "name": n, "supercategory": "none"} for i, n in enumerate(dataset.classes)
    ]
    return {"images": images, "annotations": annotations, "categories": categories}


def write(dataset: Dataset, path: str | Path) -> None:
    """Write ``dataset`` as a COCO json file. Category ids are ``class_id + 1``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(dataset), indent=2) + "\n", encoding="utf-8")
