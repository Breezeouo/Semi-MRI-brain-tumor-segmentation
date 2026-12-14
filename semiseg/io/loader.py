"""Turn the files a user picked into a Case on one reference grid."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from semiseg.core.case import Case
from semiseg.io import sequences as S

NIFTI_SUFFIXES = (".nii", ".nii.gz")


@dataclass
class Source:
    kind: str                     # "dicom" | "nifti"
    path: str                     # NIfTI file, or the first file of a DICOM series
    description: str
    seq: str | None = None        # assigned sequence ("t1n", "t1c", "t2w", "t2f"), None = not used
    is_label: bool = False        # a segmentation to overlay instead of an image
    auto: dict = field(default_factory=dict)  # automatic classification (label, confidence, reason, needs_review)
    series: object = None         # io.dicom_scan.DicomSeries for DICOM sources


def is_nifti(p: Path) -> bool:
    return p.name.lower().endswith(NIFTI_SUFFIXES)


def discover(paths, progress=None) -> list[Source]:
    """Sources found in the given files / folders: NIfTI files by name, DICOM series by header."""
    from semiseg.io.dicom_scan import scan_folder

    out: list[Source] = []
    dicom_dirs = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            niftis = sorted(f for f in p.rglob("*") if f.is_file() and is_nifti(f))
            out += [_nifti_source(f) for f in niftis]
            dicom_dirs.append(p)
        elif p.is_file() and is_nifti(p):
            out.append(_nifti_source(p))
        elif p.is_file():
            dicom_dirs.append(p.parent)
    for d in dict.fromkeys(dicom_dirs):
        for series in scan_folder(d, progress=progress):
            res = S.classify_dicom_series(series.meta)
            seq = res["label"] if res["label"] in S.SEQUENCES else None
            out.append(Source(kind="dicom", path=series.files[0], description=f'{series.description}  [{series.meta.get("n_slices")} slices]',
                              seq=seq, auto=res, series=series))
    _drop_duplicate_assignments(out)
    return out


def _nifti_source(f: Path) -> Source:
    lab = S.is_label_file(f)
    seq = None if lab else S.guess_from_filename(f)
    reason = "file name" if seq else ("looks like a segmentation" if lab else "no sequence keyword in the file name")
    return Source(kind="nifti", path=str(f), description=f.name, seq=seq, is_label=lab,
                  auto={"label": seq or ("label" if lab else "other"), "confidence": 0.9 if (seq or lab) else 0.0, "reason": reason,
                        "needs_review": not (seq or lab)})


def _drop_duplicate_assignments(sources: list[Source]) -> None:
    """Each sequence can be used once: keep the most confident (then largest) source, unassign the rest."""
    for seq in S.SEQUENCES:
        cands = [s for s in sources if s.seq == seq]
        if len(cands) < 2:
            continue
        best = max(cands, key=lambda s: (s.auto.get("confidence", 0), (s.series.meta.get("n_slices") if s.series else 0) or 0))
        for s in cands:
            if s is not best:
                s.seq = None
                s.auto = dict(s.auto, needs_review=True, reason=s.auto.get("reason", "") + f"; another {seq} was preferred")


def read_source(src: Source):
    import SimpleITK as sitk
    from semiseg.io.dicom_scan import read_series

    if src.kind == "dicom":
        return read_series(src.series)
    img = sitk.ReadImage(src.path)
    if img.GetDimension() == 4:
        size = list(img.GetSize())
        img = sitk.Extract(img, size[:3] + [0], [0, 0, 0, 0])
    return img


def brats2021_to_2023(arr: np.ndarray) -> np.ndarray:
    """BraTS 2021 used 4 for enhancing tumour; BraTS 2023 uses 3."""
    out = arr.astype(np.uint8, copy=True)
    if (arr == 4).any() and not (arr == 3).any():
        out[arr == 4] = 3
    return out


def build_case(sources: list[Source], case_id: str, register: bool = True, progress=None) -> Case:
    """Read, reorient, register and resample the assigned sources into a new Case."""
    import SimpleITK as sitk
    from semiseg.io.registration import resample_to, rigid_register, same_grid

    def say(msg, frac):
        if progress:
            progress(msg, frac)

    images = [s for s in sources if s.seq and not s.is_label]
    seqs = [s.seq for s in images]
    if not images:
        raise ValueError("請至少指定一個影像序列 (t1n / t1c / t2w / t2f)。 Assign at least one image sequence.")
    dup = {q for q in seqs if seqs.count(q) > 1}
    if dup:
        raise ValueError(f"序列重複指定: {', '.join(sorted(dup))}。 Each sequence can be assigned once.")
    ref_key = next(q for q in S.REFERENCE_PRIORITY if q in seqs)
    by_seq = {s.seq: s for s in images}

    say(f"讀取參考序列 {ref_key}", 0.05)
    ref_native = read_source(by_seq[ref_key])
    ref = sitk.DICOMOrient(sitk.Cast(ref_native, sitk.sitkFloat32), "LPS")
    case = Case(case_id=case_id, reference=ref_key, images={ref_key: ref})
    case.sources.append({"seq": ref_key, "kind": by_seq[ref_key].kind, "path": by_seq[ref_key].path,
                         "description": by_seq[ref_key].description, "registration": "reference (native grid, reoriented to LPS)",
                         "native_spacing": list(ref_native.GetSpacing()), "native_size": list(ref_native.GetSize())})

    others = [q for q in S.SEQUENCES if q in by_seq and q != ref_key]
    for i, q in enumerate(others):
        say(f"讀取並對位 {q}", 0.1 + 0.8 * i / max(1, len(others)))
        mov = sitk.Cast(read_source(by_seq[q]), sitk.sitkFloat32)
        if same_grid(mov, ref) or same_grid(sitk.DICOMOrient(mov, "LPS"), ref):
            transform, rep = None, {"kept": "same grid, no registration"}
        elif register:
            transform, rep = rigid_register(ref, mov)
        else:
            transform, rep = None, {"kept": "scanner geometry (registration off)"}
        case.images[q] = resample_to(ref, mov, transform)
        case.sources.append({"seq": q, "kind": by_seq[q].kind, "path": by_seq[q].path, "description": by_seq[q].description,
                             "registration": rep, "native_spacing": list(mov.GetSpacing()), "native_size": list(mov.GetSize())})

    for s in [s for s in sources if s.is_label]:
        say(f"讀取標籤 {Path(s.path).name}", 0.95)
        lab = read_source(s)
        arr = sitk.GetArrayFromImage(resample_to(ref, sitk.Cast(lab, sitk.sitkUInt8), None, label=True))
        case.layers["imported"] = brats2021_to_2023(arr)
        case.sources.append({"seq": "label", "kind": s.kind, "path": s.path, "description": s.description, "registration": "scanner geometry"})
        break  # one imported label per case
    case.log("imported", sequences=sorted(case.images), reference=ref_key)
    say("完成", 1.0)
    return case
