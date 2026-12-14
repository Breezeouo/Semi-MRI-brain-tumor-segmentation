"""Write a case in BraTS 2023 layout.

<out>/<ID>/<ID>-t1n.nii.gz, -t1c, -t2w, -t2f   whichever sequences the case has (reference grid, native spacing)
<out>/<ID>/<ID>-seg.nii.gz                      the segmentation chosen by ``option``
<out>/<ID>/<ID>-seg_model-<name>.nii.gz          option "both": every model result as well
<out>/<ID>/<ID>-annotation.json                 note, annotator, status, model runs, agreement, label convention

Labels follow BraTS 2023: 1 NCR, 2 SNFH, 3 ET. Nothing that identifies the patient is written:
file paths, DICOM patient fields and dates are left out (the workspace keeps the ID map locally).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from semiseg import __version__
from semiseg.core.case import MANUAL, Case, model_layer, now
from semiseg.io.sequences import SEQUENCES
from semiseg.labels import LABELS

OPTION_MANUAL, OPTION_MODEL, OPTION_BOTH = "manual", "model", "both"


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    s = int(a.sum()) + int(b.sum())
    return None if s == 0 else round(2.0 * float(np.logical_and(a, b).sum()) / s, 4)


def agreement(manual: np.ndarray, model: np.ndarray) -> dict:
    regions = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
    out = {f"dice_{r}": dice(np.isin(manual, v), np.isin(model, v)) for r, v in regions.items()}
    out["voxels_changed"] = int((manual != model).sum())
    return out


def export_case(case: Case, out_root: str | Path, export_id: str, option: str = OPTION_MANUAL, model_name: str | None = None,
                include_images: bool = True) -> Path:
    import SimpleITK as sitk

    out = Path(out_root) / export_id
    out.mkdir(parents=True, exist_ok=True)
    models_run = sorted(n[len("model_"):] for n in case.layers if n.startswith("model_"))

    if option == OPTION_MODEL:
        name = model_name or (models_run[0] if models_run else None)
        if not name or model_layer(name) not in case.layers:
            raise ValueError("此案例沒有模型結果可匯出。 This case has no model result to export.")
        main_seg, main_src = case.layers[model_layer(name)], f"model:{name}"
    else:
        if MANUAL not in case.layers:
            raise ValueError("此案例沒有人工標註可匯出。 This case has no manual annotation to export.")
        main_seg, main_src = case.layers[MANUAL], "manual"
    _check_labels(main_seg)

    written = []
    if include_images:
        for seq in SEQUENCES:
            if seq in case.images:
                f = out / f"{export_id}-{seq}.nii.gz"
                sitk.WriteImage(case.images[seq], str(f), useCompression=True)
                written.append(f.name)
    f = out / f"{export_id}-seg.nii.gz"
    sitk.WriteImage(case.label_image(main_seg), str(f), useCompression=True)
    written.append(f.name)
    if option == OPTION_BOTH:
        for name in models_run:
            arr = case.layers[model_layer(name)]
            _check_labels(arr)
            f = out / f"{export_id}-seg_model-{name}.nii.gz"
            sitk.WriteImage(case.label_image(arr), str(f), useCompression=True)
            written.append(f.name)

    agree = {}
    if MANUAL in case.layers:
        for name in models_run:
            agree[name] = agreement(case.layers[MANUAL], case.layers[model_layer(name)])
    ref = case.ref_image
    meta = {
        "id": export_id, "exported": now(), "software": f"SemiSeg {__version__}", "export_option": option, "segmentation_source": main_src,
        "label_convention": "BraTS 2023", "labels": {str(k): v["key"] for k, v in LABELS.items()},
        "sequences": [s for s in SEQUENCES if s in case.images], "reference_sequence": case.reference,
        "geometry": {"size_xyz": list(ref.GetSize()), "spacing_xyz_mm": [round(v, 5) for v in ref.GetSpacing()],
                     "note": "native grid of the reference sequence, reoriented to LPS; other sequences registered and resampled onto it"},
        "registration": {s["seq"]: s.get("registration") for s in case.sources if s.get("seq") in SEQUENCES},
        "status": case.status, "annotator": case.annotator, "note": case.note,
        "model_runs": [h for h in case.history if h.get("event") == "model_run"],
        "agreement_manual_vs_model": agree,
        "voxels_per_label": {LABELS[k]["key"]: int((main_seg == k).sum()) for k in LABELS},
        "files": written,
    }
    (out / f"{export_id}-annotation.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    case.log("exported", export_id=export_id, option=option)
    return out


def _check_labels(arr: np.ndarray) -> None:
    bad = sorted(set(np.unique(arr).tolist()) - {0, 1, 2, 3})
    if bad:
        raise ValueError(f"標籤含有非 BraTS 2023 的值: {bad}")
