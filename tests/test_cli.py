import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import assert_datasets_close

from annoconv import __version__
from annoconv.cli import main
from annoconv.formats import coco, voc, yolo
from annoconv.sizes import scan_image_sizes

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def ex(tmp_path):
    """A writable copy of the bundled example dataset."""
    dst = tmp_path / "examples"
    shutil.copytree(EXAMPLES, dst)
    return dst


def test_convert_yolo_to_coco(ex, tmp_path, capsys):
    out = tmp_path / "out.json"
    rc = main(
        [
            "convert", "--from", "yolo", "--to", "coco",
            "--images", str(ex / "images"), "--labels", str(ex / "yolo"),
            "--classes", str(ex / "classes.txt"), "--out", str(out),
        ]
    )  # fmt: skip
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Read yolo: 3 images, 6 boxes, 3 classes" in stdout
    assert json.loads(out.read_text()) == json.loads((ex / "coco/annotations.json").read_text())


def test_convert_with_sizes_csv_and_default_classes(ex, tmp_path):
    rc = main(
        [
            "convert", "--from", "yolo", "--to", "voc", "--sizes", str(ex / "sizes.csv"),
            "--labels", str(ex / "yolo"), "--out", str(tmp_path / "voc"),
        ]
    )  # fmt: skip
    assert rc == 0
    for xml in (ex / "voc").glob("*.xml"):
        assert (tmp_path / "voc" / xml.name).read_text() == xml.read_text()


def test_convert_coco_to_yolo_matches_example(ex, tmp_path):
    rc = main(
        [
            "convert", "--from", "coco", "--to", "yolo",
            "--labels", str(ex / "coco/annotations.json"), "--out", str(tmp_path / "y"),
        ]
    )  # fmt: skip
    assert rc == 0
    for txt in (ex / "yolo").glob("*.txt"):
        assert (tmp_path / "y" / txt.name).read_text() == txt.read_text()


def test_full_cli_roundtrip(ex, tmp_path):
    common = ["--classes", str(ex / "classes.txt")]
    steps = [
        ("yolo", "coco", ex / "yolo", tmp_path / "a.json"),
        ("coco", "voc", tmp_path / "a.json", tmp_path / "voc"),
        ("voc", "yolo", tmp_path / "voc", tmp_path / "yolo"),
    ]
    for src, dst, labels, out in steps:
        argv = ["convert", "--from", src, "--to", dst, "--labels", str(labels), "--out", str(out)]
        assert main([*argv, "--images", str(ex / "images"), *common]) == 0
    sizes = scan_image_sizes(ex / "images")
    classes = (ex / "classes.txt").read_text().split()
    assert_datasets_close(
        yolo.read(tmp_path / "yolo", sizes, classes), yolo.read(ex / "yolo", sizes, classes)
    )
    assert_datasets_close(
        voc.read(tmp_path / "voc", classes), coco.read(ex / "coco/annotations.json")
    )


def test_convert_refuses_invalid_without_force(ex, tmp_path, capsys):
    argv = [
        "convert", "--from", "yolo", "--to", "coco", "--images", str(ex / "images"),
        "--labels", str(ex / "broken/yolo"), "--classes", str(ex / "classes.txt"),
        "--out", str(tmp_path / "o.json"),
    ]  # fmt: skip
    assert main(argv) == 1
    assert "Refusing to write" in capsys.readouterr().out
    assert not (tmp_path / "o.json").exists()
    assert main([*argv, "--force"]) == 0
    assert (tmp_path / "o.json").exists()


def test_validate_ok(ex, capsys):
    rc = main(["validate", "--format", "voc", "--labels", str(ex / "voc"),
               "--images", str(ex / "images")])  # fmt: skip
    assert rc == 0
    assert "OK: no problems found" in capsys.readouterr().out


def test_validate_reports_problems(ex, capsys):
    rc = main(
        [
            "validate", "--format", "yolo", "--labels", str(ex / "broken/yolo"),
            "--images", str(ex / "images"), "--classes", str(ex / "classes.txt"),
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert rc == 1
    assert "unknown class id 7" in out
    assert "outside image 256x192" in out
    assert "empty box" in out
    assert "duplicate box" in out
    assert "3 error(s), 1 warning(s)" in out


def test_validate_detects_size_mismatch(ex, capsys):
    (ex / "images/shapes_03.png").unlink()
    rc = main(["validate", "--format", "coco", "--labels", str(ex / "coco/annotations.json"),
               "--images", str(ex / "images")])  # fmt: skip
    assert rc == 1
    assert "shapes_03.png: image file not found" in capsys.readouterr().out


def test_yolo_without_classes_is_an_error(tmp_path, capsys):
    (tmp_path / "labels").mkdir()
    rc = main(["validate", "--format", "yolo", "--labels", str(tmp_path / "labels"),
               "--sizes", str(EXAMPLES / "sizes.csv")])  # fmt: skip
    assert rc == 2
    assert "--classes" in capsys.readouterr().err


def test_bad_input_file_returns_2(tmp_path, capsys):
    rc = main(["validate", "--format", "coco", "--labels", str(tmp_path / "missing.json")])
    assert rc == 2
    assert "annoconv: error:" in capsys.readouterr().err


def test_argparse_rejects_unknown_format():
    with pytest.raises(SystemExit) as exc:
        main(["convert", "--from", "kitti", "--to", "coco", "--labels", "x", "--out", "y"])
    assert exc.value.code == 2


def test_console_script_subprocess(ex, tmp_path):
    exe = Path(sys.executable).with_name("annoconv")
    cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "annoconv"]
    version = subprocess.run([*cmd, "--version"], capture_output=True, text=True, check=True)
    assert version.stdout.strip() == f"annoconv {__version__}"
    proc = subprocess.run(
        [*cmd, "convert", "--from", "voc", "--to", "coco", "--labels", str(ex / "voc"),
         "--classes", str(ex / "classes.txt"), "--out", str(tmp_path / "c.json")],
        capture_output=True, text=True,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert "Wrote coco" in proc.stdout


def test_python_dash_m(ex):
    proc = subprocess.run(
        [sys.executable, "-m", "annoconv", "validate", "--format", "voc",
         "--labels", str(ex / "voc")],
        capture_output=True, text=True,
    )  # fmt: skip
    assert proc.returncode == 0
    assert "Checked voc: 3 images, 6 boxes, 3 classes" in proc.stdout
