import pytest
from conftest import CLASSES, assert_datasets_close

from annoconv.formats import yolo
from annoconv.model import FormatError


def test_write_format(dataset, tmp_path):
    yolo.write(dataset, tmp_path)
    lines = (tmp_path / "b.txt").read_text().splitlines()
    assert lines == ["1 0.078125 0.125 0.15625 0.25"]
    assert (tmp_path / "c.txt").read_text() == ""
    assert (tmp_path / "classes.txt").read_text().split() == CLASSES


def test_read_known_values(tmp_path):
    (tmp_path / "img.txt").write_text("0 0.5 0.5 0.5 0.25\n\n# comment\n")
    ds = yolo.read(tmp_path, {"img.jpg": (200, 100)}, ["x"])
    (box,) = ds.images[0].boxes
    assert box.as_tuple() == pytest.approx((50, 37.5, 150, 62.5))


def test_roundtrip(dataset, sizes, tmp_path):
    yolo.write(dataset, tmp_path)
    assert_datasets_close(yolo.read(tmp_path, sizes, dataset.classes), dataset)


def test_missing_label_file_means_no_boxes(tmp_path):
    ds = yolo.read(tmp_path, {"bg.jpg": (10, 10)}, [])
    assert ds.images[0].boxes == []


@pytest.mark.parametrize(
    "content, match",
    [("0 0.5 0.5 0.1\n", "expected 5"), ("0 a 0.5 0.1 0.1\n", "non-numeric")],
)
def test_malformed_lines(tmp_path, content, match):
    (tmp_path / "img.txt").write_text(content)
    with pytest.raises(FormatError, match=match):
        yolo.read(tmp_path, {"img.jpg": (10, 10)}, [])


def test_orphan_label_file(tmp_path):
    (tmp_path / "ghost.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    with pytest.raises(FormatError, match="no image"):
        yolo.read(tmp_path, {"img.jpg": (10, 10)}, [])


def test_missing_labels_dir(tmp_path):
    with pytest.raises(FormatError):
        yolo.read(tmp_path / "nope", {}, [])
