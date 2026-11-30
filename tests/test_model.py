import pytest

from annoconv.model import Box, Dataset, FormatError, read_classes, write_classes
from annoconv.sizes import read_sizes_csv, resolve_sizes, scan_image_sizes


def test_box_geometry():
    b = Box(0, 10, 20, 40, 60)
    assert (b.width, b.height, b.area) == (30, 40, 1200)
    assert Box(0, 10, 10, 5, 20).area == 0


def test_class_name_unknown():
    ds = Dataset(classes=["a"])
    assert ds.class_name(0) == "a"
    assert ds.class_name(5) == "unknown_5"


def test_classes_roundtrip(tmp_path):
    p = tmp_path / "classes.txt"
    write_classes(["cat", "dog"], p)
    p.write_text(p.read_text() + "\n\n")
    assert read_classes(p) == ["cat", "dog"]


def test_scan_image_sizes(images_dir):
    assert scan_image_sizes(images_dir) == {
        "a.png": (640, 480),
        "b.png": (320, 240),
        "c.png": (200, 100),
    }


def test_sizes_csv(tmp_path):
    p = tmp_path / "sizes.csv"
    p.write_text("file_name,width,height\nx.jpg,10,20\n")
    assert read_sizes_csv(p) == {"x.jpg": (10, 20)}
    assert resolve_sizes(sizes_csv=p) == {"x.jpg": (10, 20)}


def test_sizes_csv_errors(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("name,w,h\nx.jpg,1,2\n")
    with pytest.raises(FormatError, match="header"):
        read_sizes_csv(p)
    p.write_text("file_name,width,height\nx.jpg,ten,2\n")
    with pytest.raises(FormatError, match=":2:"):
        read_sizes_csv(p)


def test_resolve_sizes_requires_source(tmp_path):
    with pytest.raises(FormatError):
        resolve_sizes()
    with pytest.raises(FormatError, match="not found"):
        resolve_sizes(images_dir=tmp_path / "missing")
