"""One examination being annotated, and how it is stored in the workspace.

Geometry
--------
Every image and label of a case lives on ONE grid: the native grid of the reference sequence
(t1c if present, see io.sequences.REFERENCE_PRIORITY), reoriented to LPS with
SimpleITK.DICOMOrient. Reorientation only permutes/flips axes, so no voxel is interpolated and
the spacing is the scanner's. Other sequences are registered and resampled onto that grid.

Workspace layout
----------------
<workspace>/cases/<case_id>/case.json           metadata, sequence sources, note, status, history
<workspace>/cases/<case_id>/images/<seq>.nii.gz  images on the reference grid
<workspace>/cases/<case_id>/labels/<layer>.nii.gz manual / model_<name> / imported (uint8, BraTS codes)
<workspace>/cases/<case_id>/labels/prob_<name>.nii.gz  model foreground probability x 255 (uint8)
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STATUSES = ("new", "model_done", "in_progress", "done")
STATUS_ZH = {"new": "未處理", "model_done": "模型完成", "in_progress": "標註中", "done": "已完成"}
MANUAL = "manual"


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


@dataclass
class Case:
    case_id: str
    reference: str                                   # sequence key of the reference grid
    images: dict = field(default_factory=dict)       # seq -> SimpleITK image (float32) on the reference grid
    layers: dict = field(default_factory=dict)       # layer name -> uint8 array (z, y, x), BraTS codes
    probs: dict = field(default_factory=dict)        # model name -> uint8 array (z, y, x), P(foreground) x 255
    brain_mask: np.ndarray | None = None
    note: str = ""
    status: str = "new"
    annotator: str = ""
    sources: list = field(default_factory=list)      # per sequence: {"seq", "kind", "path", "description", "registration"}
    history: list = field(default_factory=list)      # events: {"time", "event", ...}
    folder: Path | None = None
    _arrays: dict = field(default_factory=dict, repr=False)

    # ---- geometry helpers
    @property
    def ref_image(self):
        return self.images[self.reference]

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(reversed(self.ref_image.GetSize()))  # (z, y, x)

    @property
    def spacing_zyx(self) -> tuple[float, float, float]:
        return tuple(reversed(self.ref_image.GetSpacing()))

    def array(self, seq: str) -> np.ndarray:
        """Image as a (z, y, x) float32 array (cached)."""
        import SimpleITK as sitk

        if seq not in self._arrays:
            self._arrays[seq] = sitk.GetArrayFromImage(self.images[seq]).astype(np.float32, copy=False)
        return self._arrays[seq]

    def label_image(self, arr: np.ndarray):
        import SimpleITK as sitk

        img = sitk.GetImageFromArray(arr.astype(np.uint8, copy=False))
        img.CopyInformation(self.ref_image)
        return img

    def ensure_manual(self) -> np.ndarray:
        if MANUAL not in self.layers:
            self.layers[MANUAL] = np.zeros(self.shape, dtype=np.uint8)
        return self.layers[MANUAL]

    def log(self, event: str, **kw) -> None:
        self.history.append({"time": now(), "event": event, **kw})

    # ---- persistence
    def to_json(self) -> dict:
        return {
            "case_id": self.case_id, "reference": self.reference, "sequences": sorted(self.images),
            "layers": sorted(self.layers), "probs": sorted(self.probs), "note": self.note, "status": self.status,
            "annotator": self.annotator, "sources": self.sources, "history": self.history,
            "geometry": {"size_xyz": list(self.ref_image.GetSize()), "spacing_xyz": list(self.ref_image.GetSpacing()),
                         "origin": list(self.ref_image.GetOrigin()), "direction": list(self.ref_image.GetDirection())},
            "has_brain_mask": self.brain_mask is not None, "format": "semiseg-case-1",
        }

    def save(self, folder: Path | None = None, images: bool = False) -> Path:
        """Write metadata and labels (images only when ``images`` is True: they never change after import)."""
        import SimpleITK as sitk

        folder = Path(folder or self.folder)
        self.folder = folder
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        if images:
            for seq, img in self.images.items():
                sitk.WriteImage(img, str(folder / "images" / f"{seq}.nii.gz"), useCompression=True)
        for name, arr in self.layers.items():
            sitk.WriteImage(self.label_image(arr), str(folder / "labels" / f"{_safe(name)}.nii.gz"), useCompression=True)
        for name, arr in self.probs.items():
            sitk.WriteImage(self.label_image(arr), str(folder / "labels" / f"prob_{_safe(name)}.nii.gz"), useCompression=True)
        if self.brain_mask is not None:
            sitk.WriteImage(self.label_image(self.brain_mask.astype(np.uint8)), str(folder / "labels" / "brain_mask.nii.gz"), useCompression=True)
        tmp = folder / "case.json.tmp"
        tmp.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(folder / "case.json")  # atomic: a crash never leaves a half-written case.json
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> "Case":
        import SimpleITK as sitk

        folder = Path(folder)
        meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
        images = {seq: sitk.ReadImage(str(folder / "images" / f"{seq}.nii.gz"), sitk.sitkFloat32) for seq in meta["sequences"]}
        case = cls(case_id=meta["case_id"], reference=meta["reference"], images=images, note=meta.get("note", ""),
                   status=meta.get("status", "new"), annotator=meta.get("annotator", ""), sources=meta.get("sources", []),
                   history=meta.get("history", []), folder=folder)
        for name in meta.get("layers", []):
            f = folder / "labels" / f"{_safe(name)}.nii.gz"
            if f.exists():
                case.layers[name] = sitk.GetArrayFromImage(sitk.ReadImage(str(f))).astype(np.uint8)
        for name in meta.get("probs", []):
            f = folder / "labels" / f"prob_{_safe(name)}.nii.gz"
            if f.exists():
                case.probs[name] = sitk.GetArrayFromImage(sitk.ReadImage(str(f))).astype(np.uint8)
        bm = folder / "labels" / "brain_mask.nii.gz"
        if bm.exists():
            case.brain_mask = sitk.GetArrayFromImage(sitk.ReadImage(str(bm))).astype(bool)
        return case


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def model_layer(model_name: str) -> str:
    return f"model_{model_name}"
