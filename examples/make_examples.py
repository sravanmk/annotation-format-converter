"""Regenerate the tiny sample dataset in this folder.

Draws three small synthetic images with Pillow (one coloured shape per box) and
writes the same ground-truth labels in YOLO, COCO and Pascal VOC format, plus a
deliberately broken YOLO label set for the ``validate`` demo.

    python examples/make_examples.py
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from annoconv.formats import coco, voc, yolo
from annoconv.model import Box, Dataset, ImageAnnotation, write_classes

HERE = Path(__file__).resolve().parent
CLASSES = ["circle", "square", "triangle"]
COLORS = ["#e4572e", "#29335c", "#f3a712"]

DATASET = Dataset(
    classes=CLASSES,
    images=[
        ImageAnnotation(
            "shapes_01.png",
            320,
            240,
            [Box(0, 20, 30, 120, 130), Box(1, 180, 100, 300, 220)],
        ),
        ImageAnnotation(
            "shapes_02.png",
            256,
            192,
            [Box(2, 40, 20, 200, 160), Box(0, 190, 120, 246, 176), Box(1, 8, 140, 48, 180)],
        ),
        ImageAnnotation("shapes_03.png", 200, 200, [Box(1, 50, 50, 150, 150)]),
    ],
)


def draw(img: ImageAnnotation) -> Image.Image:
    im = Image.new("RGB", (img.width, img.height), "#f4f1de")
    d = ImageDraw.Draw(im)
    for b in img.boxes:
        color = COLORS[b.class_id]
        xy = [b.xmin, b.ymin, b.xmax - 1, b.ymax - 1]
        if CLASSES[b.class_id] == "circle":
            d.ellipse(xy, fill=color)
        elif CLASSES[b.class_id] == "square":
            d.rectangle(xy, fill=color)
        else:
            d.polygon(
                [((b.xmin + b.xmax) / 2, b.ymin), (b.xmin, b.ymax - 1), (b.xmax - 1, b.ymax - 1)],
                fill=color,
            )
    return im


def main() -> None:
    for sub in ("images", "yolo", "voc", "coco", "broken"):
        shutil.rmtree(HERE / sub, ignore_errors=True)
    (HERE / "images").mkdir()
    for img in DATASET.images:
        draw(img).save(HERE / "images" / img.file_name, optimize=True)

    write_classes(CLASSES, HERE / "classes.txt")
    with open(HERE / "sizes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file_name", "width", "height"])
        for img in DATASET.images:
            w.writerow([img.file_name, img.width, img.height])

    yolo.write(DATASET, HERE / "yolo")
    coco.write(DATASET, HERE / "coco" / "annotations.json")
    voc.write(DATASET, HERE / "voc")

    broken = HERE / "broken" / "yolo"
    broken.mkdir(parents=True)
    (broken / "shapes_01.txt").write_text("0 0.21875 0.333333 0.3125 0.416667\n7 0.5 0.5 0.2 0.2\n")
    (broken / "shapes_02.txt").write_text("2 0.95 0.5 0.3 0.4\n1 0.4 0.4 0 0.1\n")
    (broken / "shapes_03.txt").write_text("1 0.5 0.5 0.5 0.5\n1 0.5 0.5 0.5 0.5\n")
    print(f"wrote sample dataset to {HERE}")


if __name__ == "__main__":
    main()
