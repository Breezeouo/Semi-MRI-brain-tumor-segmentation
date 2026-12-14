"""Tests that need no model weights (synthetic volumes)."""
import json

import numpy as np
import pytest
import SimpleITK as sitk

from semiseg.core import editing
from semiseg.core.case import Case
from semiseg.core.lesions import lesion_table
from semiseg.core.undo import UndoStack
from semiseg.core.workspace import Workspace
from semiseg.io.export import OPTION_BOTH, OPTION_MANUAL, OPTION_MODEL, export_case
from semiseg.io.loader import Source, brats2021_to_2023, build_case, discover
from semiseg.io.sequences import classify_dicom_series, guess_from_filename, is_label_file
from semiseg.labels import remap


@pytest.mark.parametrize("name,seq", [
    ("BraTS-GLI-00000-000-t1n.nii.gz", "t1n"), ("BraTS-GLI-00000-000-t1c.nii.gz", "t1c"), ("BraTS-GLI-00000-000-t2w.nii.gz", "t2w"),
    ("BraTS-GLI-00000-000-t2f.nii.gz", "t2f"), ("BraTS2021_00000_t1ce.nii.gz", "t1c"), ("BraTS2021_00000_flair.nii.gz", "t2f"),
    ("BraTS2021_00000_t1.nii.gz", "t1n"), ("BraTS2021_00000_t2.nii.gz", "t2w"), ("case_0001.nii.gz", "t1c"), ("notes.nii.gz", None)])
def test_filename_guess(name, seq):
    assert guess_from_filename(name) == seq


def test_label_file_detection():
    assert is_label_file("BraTS-GLI-00000-000-seg.nii.gz")
    assert is_label_file("case1_label.nii.gz")
    assert not is_label_file("BraTS-GLI-00000-000-t1c.nii.gz")


def test_dicom_classifier_post_and_unknown_t1():
    base = {"modality": "MR", "n_slices": 120, "echo_time": 3.0, "repetition_time": 2000}
    assert classify_dicom_series(dict(base, series_description="AX T1 SE POST"))["label"] == "t1c"
    assert classify_dicom_series(dict(base, series_description="T2 FLAIR AX", echo_time=120, inversion_time=2500))["label"] == "t2f"
    r = classify_dicom_series(dict(base, series_description="AX T1"))
    assert r["label"] == "t1n" and r["needs_review"]


def _vol(shape=(20, 40, 40), spacing=(1.0, 1.0, 3.0), origin=(0, 0, 0), seed=0, blob=True):
    rng = np.random.default_rng(seed)
    a = rng.normal(100, 5, shape).astype(np.float32)
    if blob:
        a[8:12, 15:25, 15:25] += 300
    img = sitk.GetImageFromArray(a)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


def _write(img, path):
    sitk.WriteImage(img, str(path))
    return str(path)


@pytest.fixture
def two_seq_case(tmp_path):
    t1c = _write(_vol(), tmp_path / "p_t1c.nii.gz")
    flair_img = _vol(shape=(30, 40, 40), spacing=(1.0, 1.0, 2.0), seed=1)  # different grid -> registration path
    t2f = _write(flair_img, tmp_path / "p_flair.nii.gz")
    lab = np.zeros((20, 40, 40), np.uint8)
    lab[8:12, 15:25, 15:25] = 4  # BraTS 2021 enhancing code
    lab_img = sitk.GetImageFromArray(lab)
    lab_img.CopyInformation(sitk.ReadImage(t1c))
    seg = _write(lab_img, tmp_path / "p_seg.nii.gz")
    srcs = discover([t1c, t2f, seg])
    return build_case(srcs, "TEST-00001-000"), srcs


def test_discover_and_build(two_seq_case):
    case, srcs = two_seq_case
    assert {s.seq for s in srcs if s.seq} == {"t1c", "t2f"}
    assert any(s.is_label for s in srcs)
    assert case.reference == "t1c" and set(case.images) == {"t1c", "t2f"}
    assert case.spacing_zyx == (3.0, 1.0, 1.0)  # native spacing of the reference kept
    assert case.images["t2f"].GetSize() == case.ref_image.GetSize()
    assert set(np.unique(case.layers["imported"])) == {0, 3}  # 4 -> 3


def test_brats2021_conversion_keeps_2023():
    a = np.array([0, 1, 2, 3], np.uint8)
    assert (brats2021_to_2023(a) == a).all()


def test_workspace_roundtrip_and_export(tmp_path, two_seq_case):
    case, _ = two_seq_case
    ws = Workspace(tmp_path / "ws")
    case.layers["model_X"] = case.layers["imported"].copy()
    case.ensure_manual()[...] = case.layers["imported"]
    case.layers["manual"][10, 20, 20] = 1
    case.note = "備註 note"
    ws.add_case(case, source_hint="secret/patient/path")
    c2 = ws.load(case.case_id)
    assert c2.note == "備註 note" and (c2.layers["manual"] == case.layers["manual"]).all()
    assert ws.next_case_id() == "CASE-00001-000"
    out = export_case(c2, tmp_path / "out", "BraTS-X-00001-000", option=OPTION_BOTH)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["BraTS-X-00001-000-annotation.json", "BraTS-X-00001-000-seg.nii.gz", "BraTS-X-00001-000-seg_model-X.nii.gz",
                     "BraTS-X-00001-000-t1c.nii.gz", "BraTS-X-00001-000-t2f.nii.gz"]
    meta = json.loads((out / "BraTS-X-00001-000-annotation.json").read_text(encoding="utf-8"))
    text = json.dumps(meta)
    assert "secret" not in text and "p_t1c" not in text  # no source paths in the export
    assert meta["label_convention"] == "BraTS 2023" and meta["note"] == "備註 note"
    seg = sitk.ReadImage(str(out / "BraTS-X-00001-000-seg.nii.gz"))
    assert seg.GetSpacing() == c2.ref_image.GetSpacing()
    out2 = export_case(c2, tmp_path / "out2", "M", option=OPTION_MODEL, model_name="X", include_images=False)
    assert sorted(p.name for p in out2.iterdir()) == ["M-annotation.json", "M-seg.nii.gz"]
    c2.layers["manual"][0, 0, 0] = 7
    with pytest.raises(ValueError):
        export_case(c2, tmp_path / "out3", "B", option=OPTION_MANUAL)


def test_brush_undo_fill_delete():
    layer = np.zeros((5, 30, 30), np.uint8)
    undo = UndoStack()
    rec = editing.brush(layer, [2, 15, 15], 3.0, (1, 1, 1), 3)
    undo.push("m", layer, rec)
    n = int((layer == 3).sum())
    assert n > 20 and layer[1].sum() == 0 and layer[3].sum() == 0  # 2-D disk only
    undo.undo({"m": layer})
    assert layer.sum() == 0
    undo.redo({"m": layer})
    assert int((layer == 3).sum()) == n
    # sphere touches neighbouring slices
    rec = editing.brush(layer, [2, 15, 15], 2.0, (1, 1, 1), 1, sphere=True)
    assert layer[1].any() and layer[3].any()
    # ring -> fill hole
    ring = np.zeros((3, 20, 20), np.uint8)
    ring[1, 5:15, 5:15] = 2
    ring[1, 7:13, 7:13] = 0
    editing.fill_holes_slice(ring, "axial", 1, 2)
    assert (ring[1, 5:15, 5:15] == 2).all()
    # delete component
    editing.delete_component(ring, [1, 6, 6])
    assert ring.sum() == 0


def test_brush_intensity_constraint():
    layer = np.zeros((3, 20, 20), np.uint8)
    img = np.zeros((3, 20, 20), np.float32)
    img[:, :, 10:] = 100
    editing.brush(layer, [1, 10, 10], 5.0, (1, 1, 1), 3, constraint=(img, 50, 150))
    assert layer[1, :, :10].sum() == 0 and layer[1, :, 10:].any()


def test_lesion_table_and_remap():
    lab = np.zeros((10, 30, 30), np.uint8)
    lab[2:4, 2:6, 2:6] = 3
    lab[6:9, 20:28, 20:28] = 1
    prob = (lab > 0).astype(np.uint8) * 200
    rows = lesion_table(lab, (2.0, 1.0, 1.0), prob)
    assert len(rows) == 2 and rows[0]["voxels"] > rows[1]["voxels"]
    assert abs(rows[0]["confidence"] - 200 / 255) < 1e-3
    assert rows[0]["volume_ml"] == round(3 * 8 * 8 * 2 / 1000, 3)
    v2 = np.array([0, 1, 2], np.uint8)
    assert remap(v2, {1: 1, 2: 3}).tolist() == [0, 1, 3]


def test_bundle_with_partial_folds(tmp_path):
    from semiseg.inference.bundle import load_bundles

    b = tmp_path / "M"
    (b / "fold_0").mkdir(parents=True)
    (b / "fold_0" / "weights.pth").write_bytes(b"x")
    (b / "model.json").write_text(json.dumps({"name": "M", "channels": ["t1c"], "label_map": {"1": 1}, "folds": ["0", "1", "2"],
                                              "default_folds": ["0"]}), encoding="utf-8")
    (tmp_path / "Empty").mkdir()
    (tmp_path / "Empty" / "model.json").write_text(json.dumps({"name": "E", "channels": ["t1c"], "folds": ["0"]}), encoding="utf-8")
    bundles = load_bundles(tmp_path)
    assert [x.name for x in bundles] == ["M"]
    assert bundles[0].folds == ["0"] and bundles[0].default_folds == ["0"]
