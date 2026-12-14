"""End-to-end backend check without the GUI: import -> model -> lesions -> export.

    python tools/smoke_backend.py --models <models> --work <tmp> --nifti f0 f1 f2 f3 [--gt seg.nii.gz] [--dicom folder] [--model D007]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--nifti", nargs="*", default=[])
    ap.add_argument("--dicom", default=None)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--model", default="D007")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--case-id", default="SMOKE-00001-000")
    a = ap.parse_args()

    import SimpleITK as sitk
    from semiseg.core.lesions import lesion_table
    from semiseg.core.workspace import Workspace
    from semiseg.inference.bundle import load_bundles
    from semiseg.inference.engine import run_model
    from semiseg.io.export import OPTION_BOTH, export_case
    from semiseg.io.loader import build_case, discover

    t0 = time.time()
    srcs = discover(a.nifti + ([a.dicom] if a.dicom else []))
    for s in srcs:
        print(f"  source {s.kind:5s} seq={s.seq!s:5s} label={s.is_label} review={s.auto.get('needs_review')}  {s.description[:60]}  ({s.auto.get('reason','')[:70]})")
    case = build_case(srcs, a.case_id, progress=lambda m, f: None)
    print(f"case {case.case_id}: ref={case.reference} shape={case.shape} spacing={tuple(round(v,2) for v in case.spacing_zyx)} seqs={sorted(case.images)} ({time.time()-t0:.1f}s)")
    for s in case.sources:
        print("  ", s["seq"], s["registration"])
    bundles = load_bundles(a.models)
    b = next(x for x in bundles if x.name == a.model)
    summ = run_model(case, b, bundles, {"threads": a.threads, "device": "cpu", "tta": False}, progress=lambda m, f: print("   ..", m))
    print("model:", json.dumps(summ))
    layer = case.layers[f"model_{b.name}"]
    les = lesion_table(layer, case.spacing_zyx, case.probs[b.name])
    print(f"lesions: {len(les)}", [(l['diameter_mm'], l.get('confidence')) for l in les[:6]])
    if a.gt:
        from semiseg.io.registration import resample_to
        gt = sitk.GetArrayFromImage(resample_to(case.ref_image, sitk.ReadImage(a.gt, sitk.sitkUInt8), None, label=True))
        for r, v in {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}.items():
            p, g = np.isin(layer, v), np.isin(gt, v)
            print(f"  Dice {r}: {2*(p&g).sum()/max(1,p.sum()+g.sum()):.4f}")
    ws = Workspace(a.work)
    ws.add_case(case, source_hint="smoke test")
    case2 = ws.load(case.case_id)
    assert case2.shape == case.shape and (case2.layers[f"model_{b.name}"] == layer).all(), "workspace round trip failed"
    case2.ensure_manual()[...] = layer
    case2.layers["manual"][layer == 2] = 0  # pretend edit: remove edema
    case2.note = "smoke test note 測試備註"
    out = export_case(case2, Path(a.work) / "export", case2.case_id, option=OPTION_BOTH)
    print("export:", sorted(p.name for p in out.iterdir()))
    meta = json.loads((out / f"{case2.case_id}-annotation.json").read_text(encoding="utf-8"))
    print("agreement:", meta["agreement_manual_vs_model"])
    seg = sitk.ReadImage(str(out / f"{case2.case_id}-seg.nii.gz"))
    print("seg spacing", seg.GetSpacing(), "size", seg.GetSize(), "== ref native spacing", case.sources[0]["native_spacing"])
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
