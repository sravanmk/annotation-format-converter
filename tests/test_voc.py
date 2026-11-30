import xml.etree.ElementTree as ET

import pytest
from conftest import assert_datasets_close

from annoconv.formats import voc
from annoconv.model import FormatError

VOC_XML = """<annotation>
  <filename>street.jpg</filename>
  <size><width>100</width><height>80</height><depth>3</depth></size>
  <object><name>car</name><bndbox>
    <xmin>10</xmin><ymin>12.5</ymin><xmax>50</xmax><ymax>40</ymax>
  </bndbox></object>
  <object><name>person</name><bndbox>
    <xmin>60</xmin><ymin>5</ymin><xmax>70</xmax><ymax>30</ymax>
  </bndbox></object>
</annotation>
"""


def test_write_structure(dataset, tmp_path):
    voc.write(dataset, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.xml", "b.xml", "c.xml"]
    root = ET.parse(tmp_path / "a.xml").getroot()
    assert root.findtext("filename") == "a.png"
    assert root.findtext("size/width") == "640"
    objs = root.findall("object")
    assert [o.findtext("name") for o in objs] == ["cat", "car"]
    assert objs[0].findtext("bndbox/xmax") == "110.5"
    assert objs[0].findtext("bndbox/xmin") == "10"


def test_roundtrip(dataset, tmp_path):
    voc.write(dataset, tmp_path)
    assert_datasets_close(voc.read(tmp_path, dataset.classes), dataset, tol=1e-6)


def test_read_builds_classes_in_order_of_appearance(tmp_path):
    (tmp_path / "street.xml").write_text(VOC_XML)
    ds = voc.read(tmp_path)
    assert ds.classes == ["car", "person"]
    img = ds.images[0]
    assert (img.file_name, img.width, img.height) == ("street.jpg", 100, 80)
    assert img.boxes[0].as_tuple() == (10, 12.5, 50, 40)


def test_read_unknown_class_with_fixed_list(tmp_path):
    (tmp_path / "street.xml").write_text(VOC_XML)
    ds = voc.read(tmp_path, ["car"])
    assert ds.classes == ["car"]
    unknown = ds.images[0].boxes[1]
    assert (unknown.class_id, unknown.name) == (-1, "person")
    # unknown names survive a write
    voc.write(ds, tmp_path / "out")
    assert "<name>person</name>" in (tmp_path / "out" / "street.xml").read_text()


def test_missing_filename_falls_back_to_stem(tmp_path):
    (tmp_path / "img7.xml").write_text(
        "<annotation><size><width>4</width><height>4</height></size></annotation>"
    )
    assert voc.read(tmp_path).images[0].file_name == "img7.jpg"


@pytest.mark.parametrize(
    "content, match",
    [
        ("<annotation>", "invalid xml"),
        ("<annotation></annotation>", "missing <size>"),
        ("<annotation><size><width>4</width></size></annotation>", "missing <height>"),
        (
            "<annotation><size><width>x</width><height>4</height></size></annotation>",
            "not a number",
        ),
        (
            "<annotation><size><width>4</width><height>4</height></size>"
            "<object><name>a</name></object></annotation>",
            "no <bndbox>",
        ),
    ],
)
def test_read_errors(tmp_path, content, match):
    (tmp_path / "bad.xml").write_text(content)
    with pytest.raises(FormatError, match=match):
        voc.read(tmp_path)


def test_missing_dir(tmp_path):
    with pytest.raises(FormatError):
        voc.read(tmp_path / "nope")
