"""Command-line interface: ``annoconv convert`` and ``annoconv validate``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from annoconv import __version__
from annoconv.formats import coco, voc, yolo
from annoconv.model import Dataset, FormatError, read_classes
from annoconv.sizes import resolve_sizes, scan_image_sizes
from annoconv.validate import count, validate

FORMATS = ("yolo", "coco", "voc")


def load(
    fmt: str,
    labels: Path,
    images: Path | None = None,
    sizes_csv: Path | None = None,
    classes_file: Path | None = None,
) -> Dataset:
    """Read a dataset in ``fmt`` from ``labels`` (a directory, or a json file for COCO)."""
    classes = read_classes(classes_file) if classes_file else None
    if fmt == "yolo":
        if classes is None:
            default = labels / "classes.txt"
            if not default.exists():
                raise FormatError("YOLO needs class names: pass --classes classes.txt")
            classes = read_classes(default)
        return yolo.read(labels, resolve_sizes(images, sizes_csv), classes)
    if fmt == "coco":
        return coco.read(labels, classes)
    return voc.read(labels, classes)


def save(dataset: Dataset, fmt: str, out: Path) -> None:
    {"yolo": yolo.write, "coco": coco.write, "voc": voc.write}[fmt](dataset, out)


def summary(dataset: Dataset) -> str:
    return (
        f"{len(dataset.images)} images, {dataset.num_boxes} boxes, {len(dataset.classes)} classes"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annoconv",
        description="Convert and validate object-detection labels (YOLO, COCO, Pascal VOC).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_input_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--labels",
            required=True,
            type=Path,
            help="labels directory (yolo, voc) or annotation json file (coco)",
        )
        p.add_argument(
            "--images", type=Path, help="images directory (used for image sizes / checks)"
        )
        p.add_argument("--sizes", type=Path, help="CSV with columns file_name,width,height")
        p.add_argument("--classes", type=Path, help="classes.txt, one class name per line")

    conv = sub.add_parser("convert", help="convert labels from one format to another")
    conv.add_argument("--from", dest="src", required=True, choices=FORMATS)
    conv.add_argument("--to", dest="dst", required=True, choices=FORMATS)
    add_input_args(conv)
    conv.add_argument(
        "--out",
        required=True,
        type=Path,
        help="output directory (yolo, voc) or json file (coco)",
    )
    conv.add_argument(
        "--force", action="store_true", help="write output even if validation finds errors"
    )

    val = sub.add_parser("validate", help="report invalid boxes, classes and sizes")
    val.add_argument("--format", dest="fmt", required=True, choices=FORMATS)
    add_input_args(val)
    return parser


def _report(issues) -> None:
    for issue in issues:
        print(f"  {issue}")


def cmd_convert(args: argparse.Namespace) -> int:
    dataset = load(args.src, args.labels, args.images, args.sizes, args.classes)
    print(f"Read {args.src}: {summary(dataset)}")
    issues = validate(dataset)
    errors = count(issues, "error")
    if issues:
        _report(issues)
    if errors and not args.force:
        print(f"Refusing to write: {errors} validation error(s). Use --force to write anyway.")
        return 1
    save(dataset, args.dst, args.out)
    print(f"Wrote {args.dst}: {args.out}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    dataset = load(args.fmt, args.labels, args.images, args.sizes, args.classes)
    actual = None
    if args.fmt != "yolo" and args.images is not None:
        actual = scan_image_sizes(args.images)
    issues = validate(dataset, actual)
    print(f"Checked {args.fmt}: {summary(dataset)}")
    _report(issues)
    errors, warnings = count(issues, "error"), count(issues, "warning")
    if not issues:
        print("OK: no problems found")
    else:
        print(f"{errors} error(s), {warnings} warning(s)")
    return 1 if errors else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "convert":
            return cmd_convert(args)
        return cmd_validate(args)
    except (FormatError, OSError) as exc:
        print(f"annoconv: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
