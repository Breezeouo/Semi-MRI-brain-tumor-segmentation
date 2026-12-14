"""BraTS 2023 label convention used everywhere inside SemiSeg.

    0 background
    1 NCR   necrotic / non-enhancing tumour core
    2 SNFH  surrounding non-enhancing FLAIR hyperintensity (edema)
    3 ET    enhancing tumour

Regions (BraTS evaluation): WT = {1,2,3}, TC = {1,3}, ET = {3}.
Each model bundle declares how its own output labels map onto these codes (``label_map`` in
model.json), so the rest of the program never sees model-specific codes.
"""
from __future__ import annotations

BACKGROUND, NCR, SNFH, ET = 0, 1, 2, 3
LABELS = {
    NCR: {"key": "NCR", "name": "Necrotic / non-enhancing core", "zh": "壞死／非強化核心", "rgb": (230, 60, 60)},
    SNFH: {"key": "SNFH", "name": "Edema (SNFH)", "zh": "水腫（SNFH）", "rgb": (60, 200, 90)},
    ET: {"key": "ET", "name": "Enhancing tumour", "zh": "強化腫瘤", "rgb": (250, 210, 40)},
}
REGIONS = {"WT": (NCR, SNFH, ET), "TC": (NCR, ET), "ET": (ET,)}


def lut_rgba(alpha: int = 255):
    """256-entry RGBA lookup table (numpy uint8) for label overlays; unknown codes are magenta."""
    import numpy as np

    lut = np.zeros((256, 4), dtype=np.uint8)
    lut[1:, :] = (255, 0, 255, alpha)
    for code, info in LABELS.items():
        lut[code, :3] = info["rgb"]
        lut[code, 3] = alpha
    lut[0] = 0
    return lut


def remap(label_array, mapping: dict[int, int]):
    """Map model output codes to BraTS codes; codes absent from ``mapping`` become background."""
    import numpy as np

    out = np.zeros(label_array.shape, dtype=np.uint8)
    for src, dst in mapping.items():
        out[label_array == int(src)] = int(dst)
    return out
