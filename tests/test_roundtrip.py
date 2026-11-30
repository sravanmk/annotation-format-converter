"""Chained conversions must be lossless within float rounding."""

from conftest import assert_datasets_close

from annoconv.formats import coco, voc, yolo


def test_yolo_coco_voc_yolo(dataset, sizes, tmp_path):
    yolo.write(dataset, tmp_path / "yolo1")
    ds = yolo.read(tmp_path / "yolo1", sizes, dataset.classes)

    coco.write(ds, tmp_path / "coco.json")
    ds = coco.read(tmp_path / "coco.json")

    voc.write(ds, tmp_path / "voc")
    ds = voc.read(tmp_path / "voc", ds.classes)

    yolo.write(ds, tmp_path / "yolo2")
    final = yolo.read(tmp_path / "yolo2", sizes, ds.classes)

    assert_datasets_close(final, dataset, tol=1e-2)
    for name in ("a.txt", "b.txt", "c.txt", "classes.txt"):
        assert (tmp_path / "yolo1" / name).read_text() == (tmp_path / "yolo2" / name).read_text()


def test_coco_voc_coco_is_byte_identical(dataset, tmp_path):
    coco.write(dataset, tmp_path / "a.json")
    voc.write(coco.read(tmp_path / "a.json"), tmp_path / "voc")
    coco.write(voc.read(tmp_path / "voc", dataset.classes), tmp_path / "b.json")
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()
