# annotation-format-converter

[![tests](https://github.com/sravanmk/annotation-format-converter/actions/workflows/ci.yml/badge.svg)](https://github.com/sravanmk/annotation-format-converter/actions/workflows/ci.yml)

A small Python command-line tool, `annoconv`, that converts object-detection labels
between **YOLO** (txt), **COCO** (json) and **Pascal VOC** (xml), and validates them.
It catches boxes outside the image, empty boxes and unknown class ids before they
reach a training run.

## Features

- Converts between any pair of YOLO, COCO and Pascal VOC (`yolo`, `coco`, `voc`).
- Lossless round trips: YOLO → COCO → VOC → YOLO gives back byte-identical label files
  for the bundled examples, and boxes stay within 0.01 px for images up to ~5000 px wide.
- `annoconv validate` reports boxes outside the image, empty or inverted boxes,
  unknown class ids or names, duplicate boxes, and (with `--images`) missing images
  or image sizes that disagree with the labels.
- `convert` validates first and refuses to write broken output unless you pass `--force`.
- YOLO image sizes come from the images themselves (Pillow reads only the headers) or
  from a `file_name,width,height` CSV, so you can convert without the image files.
- One runtime dependency (Pillow). The CLI uses stdlib `argparse`.

## Supported formats

All formats are read into a single internal model: a list of images, each with boxes in
absolute pixel `xmin, ymin, xmax, ymax` coordinates and a `class_id` into an ordered
class list. Each format is just a reader and a writer for that model.

| Format | `--labels` points to | Box encoding | Coordinates | Class names come from |
|---|---|---|---|---|
| YOLO | directory of `<image stem>.txt` | `class_id x_center y_center width height` | normalised to `[0, 1]` by image width/height | `--classes classes.txt` (or `classes.txt` inside the labels dir) |
| COCO | one `.json` file | `bbox: [x_min, y_min, width, height]` | absolute pixels, top-left origin | `categories` (sorted by id); written ids are `class_id + 1` |
| Pascal VOC | directory of `<image stem>.xml` | `<bndbox>` `xmin ymin xmax ymax` | absolute pixels, read and written as-is (no ±1 shift) | `<name>` of each object, in order of first appearance unless `--classes` is given |

YOLO output uses 6 decimal places; COCO and VOC output is rounded to 2 decimal places
(whole numbers are written as integers). When `--classes` is given for COCO or VOC,
names are mapped onto that list and any name that is not in it is reported as an
unknown class.

## Install

```bash
pip install git+https://github.com/sravanmk/annotation-format-converter
```

Requires Python 3.10+.

## Usage

The examples below use the sample dataset in [`examples/`](examples/): three
generated 200–320 px images with circles, squares and triangles, labelled in all three
formats (rebuild it with `python examples/make_examples.py`).

### Convert YOLO → COCO

YOLO stores normalised coordinates, so it needs image sizes: pass `--images`.

```console
$ annoconv convert --from yolo --to coco --images examples/images \
    --labels examples/yolo --classes examples/classes.txt --out out/annotations.json
Read yolo: 3 images, 6 boxes, 3 classes
Wrote coco: out/annotations.json
```

### COCO → VOC → YOLO, then check the round trip

```console
$ annoconv convert --from coco --to voc --labels out/annotations.json --out out/voc
Read coco: 3 images, 6 boxes, 3 classes
Wrote voc: out/voc

$ annoconv convert --from voc --to yolo --sizes examples/sizes.csv \
    --labels out/voc --classes examples/classes.txt --out out/yolo
Read voc: 3 images, 6 boxes, 3 classes
Wrote yolo: out/yolo

$ diff -r out/yolo examples/yolo && echo IDENTICAL
IDENTICAL
```

`--sizes` takes a CSV instead of reading the images:

```csv
file_name,width,height
shapes_01.png,320,240
shapes_02.png,256,192
shapes_03.png,200,200
```

### Validate

```console
$ annoconv validate --format voc --labels out/voc --images examples/images
Checked voc: 3 images, 6 boxes, 3 classes
OK: no problems found
```

`examples/broken/yolo` holds deliberately bad labels:

```console
$ annoconv validate --format yolo --images examples/images \
    --labels examples/broken/yolo --classes examples/classes.txt
Checked yolo: 3 images, 6 boxes, 3 classes
  ERROR   shapes_01.png: box #1 [128, 96, 192, 144]: unknown class id 7 (3 classes defined)
  ERROR   shapes_02.png: box #0 [204.8, 57.6, 281.6, 134.4]: outside image 256x192
  ERROR   shapes_02.png: box #1 [102.4, 67.2, 102.4, 86.4]: empty box (width 0, height 19.2)
  WARNING shapes_03.png: box #1 [50, 50, 150, 150]: duplicate box
3 error(s), 1 warning(s)
$ echo $?
1
```

`convert` runs the same checks and will not write broken output by default:

```console
$ annoconv convert --from yolo --to coco --images examples/images \
    --labels examples/broken/yolo --classes examples/classes.txt --out out/broken.json
Read yolo: 3 images, 6 boxes, 3 classes
  ERROR   shapes_01.png: box #1 [128, 96, 192, 144]: unknown class id 7 (3 classes defined)
  ERROR   shapes_02.png: box #0 [204.8, 57.6, 281.6, 134.4]: outside image 256x192
  ERROR   shapes_02.png: box #1 [102.4, 67.2, 102.4, 86.4]: empty box (width 0, height 19.2)
  WARNING shapes_03.png: box #1 [50, 50, 150, 150]: duplicate box
Refusing to write: 3 validation error(s). Use --force to write anyway.
```

Exit codes: `0` success, `1` validation errors, `2` bad arguments or unreadable input.

### Command reference

```console
$ annoconv convert --help
usage: annoconv convert [-h] --from {yolo,coco,voc} --to {yolo,coco,voc}
                        --labels LABELS [--images IMAGES] [--sizes SIZES]
                        [--classes CLASSES] --out OUT [--force]

options:
  -h, --help            show this help message and exit
  --from {yolo,coco,voc}
  --to {yolo,coco,voc}
  --labels LABELS       labels directory (yolo, voc) or annotation json file
                        (coco)
  --images IMAGES       images directory (used for image sizes / checks)
  --sizes SIZES         CSV with columns file_name,width,height
  --classes CLASSES     classes.txt, one class name per line
  --out OUT             output directory (yolo, voc) or json file (coco)
  --force               write output even if validation finds errors
```

`annoconv validate` takes `--format` plus the same `--labels`, `--images`, `--sizes` and
`--classes` options.

### As a library

```python
from annoconv.formats import coco, voc
from annoconv.validate import validate

ds = coco.read("out/annotations.json")
for issue in validate(ds):
    print(issue)
voc.write(ds, "out/voc")
```

## Development

```bash
git clone https://github.com/sravanmk/annotation-format-converter
cd annotation-format-converter
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -v                 # tests
.venv/bin/pytest --cov=annoconv     # with coverage
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

The tests cover each reader and writer, malformed input, the YOLO → COCO → VOC → YOLO
round trip, every validation rule, and the CLI through both `main(argv)` and a
subprocess. CI runs them on Python 3.10 and 3.12.

## Project layout

```
src/annoconv/
  model.py        Box / ImageAnnotation / Dataset (absolute xyxy pixels)
  formats/        yolo.py, coco.py, voc.py: a read() and write() each
  sizes.py        image sizes from Pillow or a CSV
  validate.py     format-independent checks
  cli.py          argparse entry point (annoconv)
examples/         generated sample images + labels in every format
tests/
```

## License

MIT. See [LICENSE](LICENSE).
