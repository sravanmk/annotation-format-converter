import json

import pytest
from conftest import assert_datasets_close

from annoconv.formats import coco
from annoconv.model import FormatError


def test_write_structure(dataset, tmp_path):
    out = tmp_path / "sub" / "ann.json"
    coco.write(dataset, out)
    data = json.loads(out.read_text())
    assert [c["name"] for c in data["categories"]] == dataset.classes
    assert [c["id"] for c in data["categories"]] == [1, 2, 3]
    assert len(data["images"]) == 3
    first = data["annotations"][0]
    assert first["bbox"] == [10, 20, 100.5, 200.25]
    assert first["category_id"] == 1
    assert first["area"] == pytest.approx(100.5 * 200.25, abs=1e-3)
    assert [a["id"] for a in data["annotations"]] == [1, 2, 3]


def test_roundtrip(dataset, tmp_path):
    coco.write(dataset, tmp_path / "a.json")
    assert_datasets_close(coco.read(tmp_path / "a.json"), dataset, tol=1e-6)


def write_json(tmp_path, data):
    p = tmp_path / "x.json"
    p.write_text(json.dumps(data))
    return p


def test_read_maps_categories_onto_given_classes(tmp_path):
    p = write_json(
        tmp_path,
        {
            "images": [{"id": 7, "file_name": "i.jpg", "width": 10, "height": 10}],
            "annotations": [
                {"image_id": 7, "category_id": 5, "bbox": [1, 2, 3, 4]},
                {"image_id": 7, "category_id": 9, "bbox": [1, 2, 3, 4]},
                {"image_id": 7, "category_id": 42, "bbox": [1, 2, 3, 4]},
            ],
            "categories": [{"id": 9, "name": "dog"}, {"id": 5, "name": "bird"}],
        },
    )
    ds = coco.read(p, classes=["dog", "cat"])
    assert ds.classes == ["dog", "cat"]
    boxes = ds.images[0].boxes
    assert [b.class_id for b in boxes] == [-1, 0, -1]
    assert boxes[0].name == "bird"
    assert boxes[2].name == "category_id=42"
    assert boxes[0].as_tuple() == (1, 2, 4, 6)

    # without explicit classes: categories sorted by id
    assert coco.read(p).classes == ["bird", "dog"]


@pytest.mark.parametrize(
    "content, match",
    [
        ("{not json", "invalid json"),
        ("[]", "not a COCO"),
        ('{"images": [{"id": 1}]}', "missing"),
        ('{"images": [], "annotations": [{"image_id": 3, "bbox": [0,0,1,1]}]}', "unknown image_id"),
        (
            '{"images": [{"id": 1, "file_name": "a", "width": 1, "height": 1}],'
            ' "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0]}]}',
            "invalid bbox",
        ),
    ],
)
def test_read_errors(tmp_path, content, match):
    p = tmp_path / "bad.json"
    p.write_text(content)
    with pytest.raises(FormatError, match=match):
        coco.read(p)


def test_missing_file(tmp_path):
    with pytest.raises(FormatError, match="not found"):
        coco.read(tmp_path / "none.json")
