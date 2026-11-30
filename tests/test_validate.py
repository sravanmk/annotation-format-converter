from annoconv.model import Box, Dataset, ImageAnnotation
from annoconv.validate import Issue, count, validate


def ds(*boxes, w=100, h=100, classes=("a", "b")):
    return Dataset(classes=list(classes), images=[ImageAnnotation("x.jpg", w, h, list(boxes))])


def messages(issues):
    return [i.message for i in issues]


def test_clean_dataset_has_no_issues(dataset):
    assert validate(dataset) == []


def test_edge_touching_box_is_fine():
    assert validate(ds(Box(0, 0, 0, 100, 100))) == []
    # tiny rounding error from normalised formats is tolerated
    assert validate(ds(Box(0, -0.001, 0, 100.004, 100))) == []


def test_outside_image():
    (issue,) = validate(ds(Box(0, 50, 50, 120, 90)))
    assert issue.severity == "error"
    assert "outside image 100x100" in issue.message
    assert "[50, 50, 120, 90]" in issue.message


def test_negative_coordinates_outside():
    assert "outside" in validate(ds(Box(0, -5, 0, 10, 10)))[0].message


def test_empty_boxes():
    issues = validate(ds(Box(0, 10, 10, 10, 20), Box(0, 10, 30, 20, 25)))
    assert count(issues, "error") == 2
    assert all("empty box" in m for m in messages(issues))


def test_unknown_class_id_and_name():
    issues = validate(ds(Box(5, 1, 1, 2, 2), Box(-1, 1, 1, 3, 3, name="zebra")))
    assert "unknown class id 5 (2 classes defined)" in issues[0].message
    assert "unknown class 'zebra'" in issues[1].message


def test_duplicate_is_warning():
    issues = validate(ds(Box(0, 1, 1, 5, 5), Box(0, 1, 1, 5, 5), Box(1, 1, 1, 5, 5)))
    assert [(i.severity, "duplicate" in i.message) for i in issues] == [("warning", True)]


def test_invalid_image_size():
    (issue,) = validate(ds(Box(0, 1, 1, 2, 2), w=0))
    assert "invalid image size 0x100" in issue.message


def test_actual_sizes_checks():
    d = Dataset(
        classes=["a"],
        images=[ImageAnnotation("x.jpg", 10, 10), ImageAnnotation("y.jpg", 10, 10)],
    )
    issues = validate(d, {"x.jpg": (20, 10)})
    assert messages(issues) == [
        "size 10x10 in labels but image is 20x10",
        "image file not found in images directory",
    ]


def test_issue_str():
    assert str(Issue("error", "x.jpg", "bad")) == "ERROR   x.jpg: bad"
