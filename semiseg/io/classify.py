# Vendored from brain-mets-seg-v2 (bmseg2/dicom/classify.py, 2026-12-08, including the bare-"POST" rule).
# Kept as a copy so the desktop app has no dependency on the research pipeline.
"""Step 2 of the DICOM pipeline: decide which MRI sequence each volume is.

Why rules instead of a trained classifier
-----------------------------------------
The series description is free text typed by technologists, so it cannot be trusted alone;
the acquisition physics (TR / TE / TI) cannot be mistyped. The classifier therefore combines
both and records *why* it decided, so every decision can be audited in ``series_index.csv``.
Anything uncertain is flagged ``needs_review`` instead of being guessed silently, and a human
can overrule any row through the ``label_override`` column.

Labels
------
t1c  T1 post-contrast      t1n  T1 native        t2f  T2 FLAIR       t2w  T2
t1?  T1 with unknown contrast status (resolved per study, see ``resolve_study``)
dwi / adc / swi / pwi / mra / localizer / derived / other / non_mr  -> not used for segmentation
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

TARGET_LABELS = ("t1c", "t1n", "t2f", "t2w")

# ---- text patterns (matched against "series_description | protocol_name | sequence_name", lower case)
_RE_LOCALIZER = re.compile(r"(?<![a-z])(loc|localizer|localiser|scout|survey|3[- ]?plane|tri[- ]?plan|aahead|calibration|asset cal|ref scan|smartbrain)(?![a-z])")
_RE_DWI = re.compile(r"(?<![a-z])(dwi|dw[_ -]?epi|diff|diffusion|dti|trace|resolve|b[ _-]?\d{3,4}|ep_b\d+)(?![a-z])")
_RE_ADC = re.compile(r"(?<![a-z])(adc|apparent diffusion|exp(onential)?[ _-]?adc|fa map|fractional anisotropy)(?![a-z])")
_RE_SWI = re.compile(r"(?<![a-z])(swi|swan|susceptibility|venobold|t2\*|t2[ _-]?star|merge|medic|mip[ _-]?swi|phase|pha)(?![a-z])")
_RE_PWI = re.compile(r"(?<![a-z])(perf|perfusion|pwi|dsc|dce|asl|pcasl|cbf|cbv|mtt|ttp|ktrans)(?![a-z])")
_RE_MRA = re.compile(r"(?<![a-z])(mra|mrv|tof|angio|angiography|venography|pc[ _-]?3d|twist|tricks)(?![a-z])")
_RE_FLAIR = re.compile(r"(?<![a-z])(flair|dark[ _-]?fluid|tirm|t2[ _-]?ir)(?![a-z])")
_RE_T2 = re.compile(r"(?<![a-z0-9])t2(?![0-9*])")
_RE_T1 = re.compile(r"(?<![a-z0-9])t1(?![0-9])|mp[ _-]?rage|mpr(?![a-z])|bravo|spgr|fspgr|tfe|ffe|vibe|stealth|navigation|ir[ _-]?fspgr|3d[ _-]?t1")
_RE_DERIVED_NAME = re.compile(r"(?<![a-z])(mip|minip|sub|subtraction|reformat|screen ?save|report|dose|fusion|colou?r)(?![a-z])")

# post-contrast / pre-contrast wording. "post" alone is deliberately NOT a keyword: it also
# appears in "posterior fossa".
_RE_POST = re.compile(
    r"\+\s*c(?![a-z])|(?<![a-z])c\s*\+|(?<![a-z])(gd|gad|gado|gadolinium|contrast|ce|km|enhanced|postcontrast|post[ _-]?(gd|gad|con|contrast|c)|w[ /_-]?c|with[ _-]?con\w*|dotarem|gadovist|magnevist|multihance|prohance|omniscan)(?![a-z])"
)
_RE_PRE = re.compile(r"(?<![a-z])(pre|precontrast|pre[ _-]?(gd|gad|con|contrast|c)|non[ _-]?con\w*|non[ _-]?ce|w[ /_-]?o|without|plain|nativ\w*|nc)(?![a-z])")
# A bare word "POST" (e.g. "AX T1 SE POST") usually means post-contrast, but "T1 POST FOSSA" means posterior
# fossa, so it is accepted only when not followed by a fossa word, and always sent to human review.
_RE_BARE_POST = re.compile(r"(?<![a-z])post(?![a-z])(?!\s*[-_]?\s*(fossa|fos|pf)(?![a-z]))")
_NO_CONTRAST_AGENT = {"", "no", "none", "n", "0", "null", "nil"}


def _f(row: dict[str, Any], key: str) -> float | None:
    val = row.get(key)
    if val is None or val == "":
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # drop NaN


def classify_series(row: dict[str, Any], min_slices: int = 10) -> dict[str, Any]:
    """Classify one volume. Returns {'label', 'confidence', 'reason', 'needs_review'}."""
    text = " | ".join(str(row.get(k) or "") for k in ("series_description", "protocol_name", "sequence_name")).lower()
    image_type = str(row.get("image_type") or "").upper()
    tr, te, ti = _f(row, "repetition_time"), _f(row, "echo_time"), _f(row, "inversion_time")
    b_value = _f(row, "b_value")
    n_slices = int(_f(row, "n_slices") or 0)

    def result(label: str, conf: float, reason: str, review: bool = False) -> dict[str, Any]:
        return {"label": label, "confidence": round(conf, 2), "reason": reason, "needs_review": bool(review)}

    if str(row.get("modality") or "").upper() != "MR":
        return result("non_mr", 1.0, f"Modality={row.get('modality')}")

    # ---- things that are never a structural input image
    if _RE_ADC.search(text) or "ADC" in image_type.split("\\"):
        return result("adc", 0.9, "ADC / diffusion map by name or ImageType")
    if _RE_DWI.search(text) or (b_value is not None and b_value > 0) or "DIFFUSION" in image_type:
        return result("dwi", 0.9, "diffusion keyword, b-value or ImageType")
    if _RE_PWI.search(text) or "PERFUSION" in image_type:
        return result("pwi", 0.85, "perfusion keyword or ImageType")
    if _RE_MRA.search(text) or "ANGIO" in str(row.get("sequence_variant") or "").upper():
        return result("mra", 0.85, "angiography keyword")
    if _RE_SWI.search(text):
        return result("swi", 0.85, "susceptibility / T2* keyword")
    if _RE_LOCALIZER.search(text) or "LOCALIZER" in image_type:
        return result("localizer", 0.95, "localizer keyword or ImageType")
    if n_slices < min_slices:
        return result("localizer", 0.7, f"only {n_slices} slices (< {min_slices})")
    if _RE_DERIVED_NAME.search(text) or any(t in image_type for t in ("MIP", "PROJECTION IMAGE", "SUBTRACT")):
        return result("derived", 0.8, "derived / reformatted image by name or ImageType")

    # ---- evidence from the name and from the physics
    name_flair, name_t2, name_t1 = bool(_RE_FLAIR.search(text)), bool(_RE_T2.search(text)), bool(_RE_T1.search(text))
    phys = None  # physics-based guess
    if te is not None:
        if ti is not None and ti >= 1500 and te >= 60:
            phys = "t2f"  # long TI nulls CSF, long TE gives T2 weighting
        elif te >= 60 and (tr is None or tr >= 1500):
            phys = "t2w"
        elif te <= 30 and (tr is None or tr <= 3000):
            # spin-echo T1 (TR < ~1000), gradient-echo T1 (TR tens of ms) and
            # inversion-prepared 3D T1 such as MPRAGE (TR ~2000, TI ~900) all end up here
            phys = "t1"

    # T1-FLAIR is a T1-weighted image despite the name: short TE, TI well below 1500 ms
    if name_flair and (name_t1 and not name_t2) and (te is None or te <= 30):
        label, conf, reason = "t1", 0.8, "T1-FLAIR (FLAIR keyword but T1 keyword and short TE)"
    elif name_flair and te is not None and te <= 30 and ti is not None and ti < 1500:
        label, conf, reason = "t1", 0.7, "FLAIR keyword but TE/TI indicate T1-FLAIR"
    elif name_flair:
        label = "t2f"
        conf, reason = (0.95, "FLAIR keyword + TE/TI agree") if phys == "t2f" else (0.75, "FLAIR keyword")
        if phys == "t1":
            conf, reason = 0.5, "FLAIR keyword but physics looks T1"
    elif phys == "t2f":
        label, conf, reason = "t2f", 0.7, f"TI={ti:.0f} ms and TE={te:.0f} ms indicate FLAIR (no keyword)"
    elif name_t2 and not name_t1:
        label = "t2w"
        conf, reason = (0.95, "T2 keyword + TE agrees") if phys == "t2w" else (0.7, "T2 keyword")
        if phys == "t1":
            conf, reason = 0.5, "T2 keyword but physics looks T1"
    elif name_t1 and not name_t2:
        label = "t1"
        conf, reason = (0.95, "T1 keyword + TE agrees") if phys == "t1" else (0.7, "T1 keyword")
        if phys in ("t2w", "t2f"):
            conf, reason = 0.5, "T1 keyword but physics looks T2"
    elif phys == "t2w":
        label, conf, reason = "t2w", 0.6, f"TE={te:.0f} ms indicates T2 (no keyword)"
    elif phys == "t1":
        label, conf, reason = "t1", 0.6, f"TE={te:.0f} ms indicates T1 (no keyword)"
    else:
        return result("other", 0.3, "no keyword and no usable TR/TE", review=True)

    if label != "t1":
        return result(label, conf, reason, review=conf < 0.6)

    # ---- T1: contrast status
    agent = str(row.get("contrast_agent") or "").strip().lower()
    has_agent_tag = agent not in _NO_CONTRAST_AGENT
    says_post, says_pre = bool(_RE_POST.search(text)), bool(_RE_PRE.search(text))
    if says_post and not says_pre:
        return result("t1c", min(conf, 0.9), reason + "; post-contrast wording", review=conf < 0.6)
    if says_pre and not says_post:
        if has_agent_tag:
            return result("t1n", 0.5, reason + "; pre-contrast wording BUT ContrastBolusAgent is set", review=True)
        return result("t1n", min(conf, 0.9), reason + "; pre-contrast wording", review=conf < 0.6)
    if has_agent_tag:
        return result("t1c", min(conf, 0.8), reason + f"; ContrastBolusAgent='{agent}'", review=conf < 0.6)
    if not says_pre and _RE_BARE_POST.search(text):
        return result("t1c", min(conf, 0.6), reason + "; bare 'POST' (not posterior fossa) - confirm it means post-contrast", review=True)
    return result("t1?", min(conf, 0.6), reason + "; contrast status not stated", review=True)


def _time_key(row: dict[str, Any]) -> float:
    """Acquisition time as seconds since midnight (falls back to the series number)."""
    for key in ("acquisition_time", "series_time"):
        raw = str(row.get(key) or "").strip()
        if len(raw) >= 6 and raw[:6].isdigit():
            return int(raw[:2]) * 3600 + int(raw[2:4]) * 60 + float(raw[4:] or 0)
    return float(row.get("series_number") or 0)


def _protocol_signature(row: dict[str, Any]) -> tuple:
    """Two volumes with the same signature are the same sequence run twice."""
    text = re.sub(r"[^a-z0-9]+", " ", str(row.get("series_description") or row.get("protocol_name") or "").lower()).strip()
    tr, te = _f(row, "repetition_time"), _f(row, "echo_time")
    return (text, _f(row, "rows"), _f(row, "cols"), None if tr is None else round(tr, -1), None if te is None else round(te))


def resolve_study(rows: list[dict[str, Any]]) -> None:
    """Resolve 't1?' volumes using the other volumes of the same study (modifies rows in place).

    Only inferences that follow from how an examination is run are made, and every one of them
    is flagged ``needs_review``:
      1. Contrast agent stays in the tissue for the rest of the examination, so a T1 acquired
         after a known post-contrast series is post-contrast.
      2. The same T1 protocol run twice in one examination is the usual pre/post pair:
         the first run is native, the repeat is post-contrast.
      3. A T1 acquired after a known native T1 is post-contrast.
    A T1 acquired *before* the first known post-contrast series is NOT assumed to be native
    (the injection may have happened earlier), and a single undecided T1 stays 't1?': a human
    confirms it in ``label_override`` or the converter is run with ``--assume-single-t1-is-post``.
    """
    by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_study[str(row.get("study_uid"))].append(row)
    for study_rows in by_study.values():
        # rule 1
        post_times = [_time_key(r) for r in study_rows if r.get("label") == "t1c"]
        if post_times:
            first_post = min(post_times)
            for r in study_rows:
                if r.get("label") == "t1?" and _time_key(r) > first_post:
                    r.update(label="t1c", confidence=0.6, needs_review=True, reason=r["reason"] + "; acquired after a post-contrast series")
        # rule 2
        groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for r in study_rows:
            if r.get("label") == "t1?":
                groups[_protocol_signature(r)].append(r)
        for members in groups.values():
            members.sort(key=_time_key)
            if len(members) >= 2 and _time_key(members[0]) < _time_key(members[-1]):
                members[0].update(label="t1n", confidence=0.55, needs_review=True,
                                  reason=members[0]["reason"] + "; first run of a T1 protocol that was repeated in this examination")
                for r in members[1:]:
                    if _time_key(r) > _time_key(members[0]):
                        r.update(label="t1c", confidence=0.55, needs_review=True,
                                 reason=r["reason"] + "; repeat of a T1 protocol already run in this examination")
        # rule 3
        native_times = [_time_key(r) for r in study_rows if r.get("label") == "t1n"]
        if native_times:
            first_native = min(native_times)
            for r in study_rows:
                if r.get("label") == "t1?" and _time_key(r) > first_native:
                    r.update(label="t1c", confidence=0.55, needs_review=True, reason=r["reason"] + "; acquired after the native T1 of this examination")


def effective_label(row: dict[str, Any]) -> str:
    """Human override wins over the automatic label."""
    override = row.get("label_override")
    if override is not None and str(override).strip() and str(override).strip().lower() != "nan":
        return str(override).strip().lower()
    return str(row.get("label") or "other")


def _quality_score(row: dict[str, Any]) -> tuple:
    """Higher is better. Prefers thin-slice, 3D, complete, original volumes with large coverage."""
    spacing = _f(row, "slice_spacing") or _f(row, "slice_thickness") or 99.0
    px = _f(row, "pixel_spacing_row") or 1.0
    is_3d = str(row.get("mr_acquisition_type") or "").upper() == "3D"
    complete = not (row.get("n_missing_slices") or 0) and row.get("uniform_spacing") is not False
    original = "DERIVED" not in str(row.get("image_type") or "").upper()
    coverage = _f(row, "coverage_mm") or 0.0
    covers_brain = coverage >= 120.0  # a whole adult brain needs roughly 12 cm or more
    return (complete, covers_brain, -round(spacing, 1), is_3d, original, -px, _f(row, "confidence") or 0.0, _time_key(row))


def select_series(study_rows: list[dict[str, Any]], labels=TARGET_LABELS) -> dict[str, dict[str, Any]]:
    """Pick the best volume per target sequence for one study."""
    chosen: dict[str, dict[str, Any]] = {}
    for label in labels:
        candidates = [r for r in study_rows if effective_label(r) == label]
        if candidates:
            chosen[label] = max(candidates, key=_quality_score)
    return chosen
