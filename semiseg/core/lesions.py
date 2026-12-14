"""Per-lesion summary of a label layer (3-D connected components of the tumour)."""
from __future__ import annotations

import numpy as np


def lesion_table(labels: np.ndarray, spacing_zyx, prob: np.ndarray | None = None, min_voxels: int = 1) -> list[dict]:
    from scipy import ndimage

    fg = labels > 0
    if not fg.any():
        return []
    cc, n = ndimage.label(fg, structure=np.ones((3, 3, 3), bool))
    vox_ml = float(np.prod(spacing_zyx)) / 1000.0
    objs = ndimage.find_objects(cc)
    out = []
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        m = cc[sl] == i
        nvox = int(m.sum())
        if nvox < min_voxels:
            continue
        sub = labels[sl][m]
        idx = np.argwhere(m)
        centre = tuple(int(round(c)) for c in (idx.mean(0) + [s.start for s in sl]))
        vol = nvox * vox_ml
        row = {"id": i, "voxels": nvox, "volume_ml": round(vol, 3), "diameter_mm": round((6 * vol * 1000 / np.pi) ** (1 / 3), 1),
               "centre_zyx": centre, "bbox": [(s.start, s.stop) for s in sl],
               "ncr": int((sub == 1).sum()), "snfh": int((sub == 2).sum()), "et": int((sub == 3).sum())}
        if prob is not None:
            row["confidence"] = round(float(prob[sl][m].mean()) / 255.0, 3)
        out.append(row)
    out.sort(key=lambda r: -r["voxels"])
    return out
