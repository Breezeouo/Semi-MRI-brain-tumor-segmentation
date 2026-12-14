"""The four BraTS sequences and how an input file or series is matched to one of them."""
from __future__ import annotations

import re
from pathlib import Path

# BraTS 2023 suffixes, in the order BraTS lists them
SEQUENCES = ("t1n", "t1c", "t2w", "t2f")
SEQUENCE_NAMES = {"t1n": "T1 native", "t1c": "T1 post-contrast", "t2w": "T2", "t2f": "T2 FLAIR"}
# reference-space priority: the segmentation lives on the grid of the first available one
REFERENCE_PRIORITY = ("t1c", "t1n", "t2f", "t2w")

# filename tokens, checked in this order (FLAIR before T2, T1c before T1)
_NAME_RULES = [
    ("t2f", re.compile(r"(?<![a-z0-9])(t2f|flair|t2[-_ ]?flair|t2[-_ ]?fl)(?![a-z0-9])")),
    ("t1c", re.compile(r"(?<![a-z0-9])(t1c|t1ce|t1gd|t1[-_ ]?gd|t1[-_ ]?post|t1[-_ ]?c|t1[-_ ]?contrast|t1[-_ ]?\+c|post[-_ ]?gd|t1w?[-_ ]?ce)(?![a-z0-9])")),
    ("t2w", re.compile(r"(?<![a-z0-9])(t2w|t2)(?![a-z0-9*])")),
    ("t1n", re.compile(r"(?<![a-z0-9])(t1n|t1w|t1|t1[-_ ]?pre|t1[-_ ]?native)(?![a-z0-9])")),
]
# nnU-Net style channel suffixes for a 4-channel BraTS model: case_0000 .. case_0003
_NNUNET_CHANNEL = re.compile(r"_(000[0-3])\.nii(\.gz)?$")
_NNUNET_ORDER = {"0000": "t1n", "0001": "t1c", "0002": "t2w", "0003": "t2f"}


def guess_from_filename(path: str | Path) -> str | None:
    """Best guess of the sequence from a NIfTI file name, or None."""
    name = Path(path).name.lower()
    stem = re.sub(r"\.nii(\.gz)?$", "", name)
    for key, rx in _NAME_RULES:
        if rx.search(stem):
            return key
    m = _NNUNET_CHANNEL.search(name)
    if m:
        return _NNUNET_ORDER[m.group(1)]
    return None


def is_label_file(path: str | Path) -> bool:
    """True for files that look like segmentations rather than images (BraTS '-seg', '_seg', 'label', 'mask')."""
    stem = re.sub(r"\.nii(\.gz)?$", "", Path(path).name.lower())
    return bool(re.search(r"(?<![a-z])(seg|label|labels|mask|segmentation)(?![a-z])", stem.replace("-", "_").replace("_", " ")))


def classify_dicom_series(meta: dict) -> dict:
    """Classify a DICOM series from its header fields (see io.dicom_scan). Returns label/confidence/reason/needs_review.

    't1?' (T1 with unknown contrast status) is returned as 't1n' with needs_review, because the
    technician confirms every assignment in the import dialog anyway.
    """
    from semiseg.io.classify import classify_series

    res = classify_series(meta)
    if res["label"] == "t1?":
        res = dict(res, label="t1n", needs_review=True, reason=res["reason"] + " (assumed native; please confirm)")
    return res
