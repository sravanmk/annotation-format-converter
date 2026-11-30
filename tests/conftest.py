from __future__ import annotations

import pytest
from PIL import Image

from annoconv.model import Box, Dataset, ImageAnnotation

CLASSES = ["cat", "dog", "car"]


def make_dataset() -> Dataset:
    return Dataset(
        classes=list(CLASSES),
        images=[
            ImageAnnotation(
                "a.png",
                640,
                480,
                [Box(0, 10.0, 20.0, 110.5, 220.25), Box(2, 300.0, 100.0, 640.0, 480.0)],
            ),
            ImageAnnotation("b.png", 320, 240, [Box(1, 0.0, 0.0, 50.0, 60.0)]),
            ImageAnnotation("c.png", 200, 100, []),
        ],
    )


def assert_datasets_close(a: Dataset, b: Dataset, tol: float = 1e-2) -> None:
    assert a.classes == b.classes
    assert [i.file_name for i in a.images] == [i.file_name for i in b.images]
    for ia, ib in zip(a.images, b.images, strict=True):
        assert (ia.width, ia.height) == (ib.width, ib.height)
        assert len(ia.boxes) == len(ib.boxes), ia.file_name
        for ba, bb in zip(ia.boxes, ib.boxes, strict=True):
            assert ba.class_id == bb.class_id
            for va, vb in zip(ba.as_tuple(), bb.as_tuple(), strict=True):
                assert va == pytest.approx(vb, abs=tol)


@pytest.fixture
def dataset() -> Dataset:
    return make_dataset()


@pytest.fixture
def images_dir(tmp_path):
    """A directory of real (blank) images matching make_dataset()'s sizes."""
    d = tmp_path / "images"
    d.mkdir()
    for img in make_dataset().images:
        Image.new("RGB", (img.width, img.height), "white").save(d / img.file_name)
    return d


@pytest.fixture
def sizes(dataset):
    return {img.file_name: (img.width, img.height) for img in dataset.images}
