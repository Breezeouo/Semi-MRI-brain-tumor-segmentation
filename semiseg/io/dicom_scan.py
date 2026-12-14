"""Find the MR series in a folder of DICOM files and read one series as a 3-D volume.

Only headers are read during the scan (``stop_before_pixels``), so even large folders scan in
seconds. A series is split further when it mixes slice orientations or echoes, because those
cannot form one volume.
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class DicomSeries:
    uid: str
    files: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def description(self) -> str:
        return str(self.meta.get("series_description") or self.meta.get("protocol_name") or "(no description)")


def _val(ds, name, default=None):
    v = getattr(ds, name, default)
    if v is None:
        return default
    try:
        if hasattr(v, "__iter__") and not isinstance(v, (str, bytes)):
            return [float(x) for x in v]
    except (TypeError, ValueError):
        return str(v)
    return v


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _iter_files(root: Path):
    for dirpath, _, names in os.walk(root):
        for n in names:
            if n.startswith(".") or n.lower().endswith((".nii", ".nii.gz", ".json", ".txt", ".csv", ".xml", ".png", ".jpg", ".zip")):
                continue
            yield os.path.join(dirpath, n)


def scan_folder(root: str | Path, progress=None) -> list[DicomSeries]:
    """All volumetric MR(-like) series under ``root``, largest first."""
    import pydicom

    groups: dict[tuple, list] = defaultdict(list)
    files = list(_iter_files(Path(root)))
    for i, f in enumerate(files):
        if progress and i % 200 == 0:
            progress(i, len(files))
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        except Exception:
            continue
        uid = getattr(ds, "SeriesInstanceUID", None)
        if uid is None or not hasattr(ds, "Rows"):
            continue
        iop = _val(ds, "ImageOrientationPatient")
        iop_key = tuple(round(v, 2) for v in iop) if isinstance(iop, list) and len(iop) == 6 else None
        echo = _num(getattr(ds, "EchoNumbers", None))
        groups[(str(uid), iop_key, echo)].append((f, ds))

    out = []
    per_uid = defaultdict(int)
    for k in groups:
        per_uid[k[0]] += 1
    part_no = defaultdict(int)
    for (uid, iop_key, echo), items in groups.items():
        f0, ds = items[0]
        n_frames = int(_num(getattr(ds, "NumberOfFrames", 1)) or 1)
        meta = {
            "modality": str(getattr(ds, "Modality", "")),
            "series_description": str(getattr(ds, "SeriesDescription", "") or ""),
            "protocol_name": str(getattr(ds, "ProtocolName", "") or ""),
            "sequence_name": str(getattr(ds, "SequenceName", "") or ""),
            "image_type": "\\".join(str(x) for x in (getattr(ds, "ImageType", []) or [])),
            "repetition_time": _num(getattr(ds, "RepetitionTime", None)),
            "echo_time": _num(getattr(ds, "EchoTime", None)),
            "inversion_time": _num(getattr(ds, "InversionTime", None)),
            "b_value": _num(getattr(ds, "DiffusionBValue", None)),
            "contrast_agent": str(getattr(ds, "ContrastBolusAgent", "") or ""),
            "acquisition_time": str(getattr(ds, "AcquisitionTime", "") or ""),
            "series_time": str(getattr(ds, "SeriesTime", "") or ""),
            "series_number": _num(getattr(ds, "SeriesNumber", None)),
            "study_uid": str(getattr(ds, "StudyInstanceUID", "")),
            "frame_of_reference_uid": str(getattr(ds, "FrameOfReferenceUID", "") or ""),
            "rows": _num(getattr(ds, "Rows", None)),
            "cols": _num(getattr(ds, "Columns", None)),
            "n_slices": len(items) if n_frames == 1 else n_frames,
            "slice_thickness": _num(getattr(ds, "SliceThickness", None)),
            "patient_id": str(getattr(ds, "PatientID", "") or ""),
            "study_date": str(getattr(ds, "StudyDate", "") or ""),
        }
        if echo is not None and per_uid[uid] > 1:
            meta["series_description"] += f" (echo {int(echo)})"
        files = _sort_slices(items) if n_frames == 1 else [f0]
        n_parts = per_uid[uid]
        part_no[uid] += 1
        out.append(DicomSeries(uid=uid if n_parts == 1 else f"{uid}#{part_no[uid]}", files=files, meta=meta))
    out.sort(key=lambda s: (-(s.meta["n_slices"] or 0), s.meta.get("series_number") or 0))
    return out


def _sort_slices(items):
    """Order slice files along the slice normal; drop exact duplicate positions."""
    def pos(ds):
        ipp = _val(ds, "ImagePositionPatient")
        iop = _val(ds, "ImageOrientationPatient")
        if isinstance(ipp, list) and isinstance(iop, list) and len(iop) == 6:
            n = np.cross(iop[:3], iop[3:])
            return float(np.dot(n, ipp))
        return float(_num(getattr(ds, "InstanceNumber", 0)) or 0)

    seen, out = set(), []
    for f, ds in sorted(items, key=lambda it: pos(it[1])):
        p = round(pos(ds), 3)
        if p in seen:
            continue
        seen.add(p)
        out.append(f)
    return out


def read_series(series: DicomSeries):
    """The series as a SimpleITK image (float32)."""
    import SimpleITK as sitk

    if len(series.files) == 1:
        img = sitk.ReadImage(series.files[0])
    else:
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(series.files)
        img = reader.Execute()
    if img.GetDimension() == 4:  # e.g. a single multi-frame file with a time axis: keep the first volume
        size = list(img.GetSize())
        img = sitk.Extract(img, size[:3] + [0], [0, 0, 0, 0])
    return sitk.Cast(img, sitk.sitkFloat32)
