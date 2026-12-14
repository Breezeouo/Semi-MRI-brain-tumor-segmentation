"""Run a model bundle on a Case (CPU by default) and turn its output into BraTS-coded layers."""
from __future__ import annotations

import time

import numpy as np

from semiseg.core.case import Case, model_layer
from semiseg.inference.bundle import ModelBundle
from semiseg.labels import remap

SKULL_AUTO, SKULL_ALWAYS, SKULL_NEVER = "auto", "always", "never"


class Cancelled(Exception):
    pass


def looks_skull_stripped(arr: np.ndarray) -> bool:
    """Skull-stripped volumes (BraTS style) have a large exactly-zero background."""
    return float((arr == 0).mean()) > 0.4


def brain_mask_for(case: Case, bundles: list[ModelBundle], mode: str, settings: dict, progress=None) -> tuple[np.ndarray | None, str]:
    """(mask, how) for the case, computing it with the HD-BET bundle when needed."""
    if case.brain_mask is not None:
        return case.brain_mask, "cached"
    ref = case.array(case.reference)
    if mode == SKULL_NEVER:
        return None, "skull stripping off"
    if mode == SKULL_AUTO and looks_skull_stripped(ref):
        mask = np.zeros(ref.shape, bool)
        for seq in case.images:
            mask |= case.array(seq) != 0
        case.brain_mask = mask
        return mask, "input already skull-stripped"
    hdbet = next((b for b in bundles if b.task == "brainmask"), None)
    if hdbet is None:
        raise RuntimeError("需要去顱骨但找不到 HD-BET 模型套件 (models/HD-BET)。 Skull stripping needs the HD-BET model bundle.")
    if progress:
        progress("去顱骨（HD-BET）…", 0.05)
    pred = hdbet.build_predictor(tta=False, threads=settings.get("threads"), device=settings.get("device", "cpu"), tile_step=settings.get("tile_step"))
    seg = pred.predict_single_npy_array(ref[None].astype(np.float32), {"spacing": list(case.spacing_zyx)}, None, None, False)
    mask = np.asarray(seg) > 0
    case.brain_mask = mask
    case.log("brain_mask", method="HD-BET", voxels=int(mask.sum()))
    return mask, "HD-BET"


def run_model(case: Case, bundle: ModelBundle, all_bundles: list[ModelBundle], settings: dict, progress=None) -> dict:
    """Predict with ``bundle``; stores layer model_<name> and probability; returns a summary dict."""
    t0 = time.time()
    missing = bundle.missing_channels(set(case.images))
    if missing:
        raise ValueError(f"{bundle.display_name} 需要序列: {', '.join(missing)}")
    mask, how = (None, "not needed")
    if bundle.meta.get("brain_extracted_input", True):
        mask, how = brain_mask_for(case, all_bundles, settings.get("skull_strip", SKULL_AUTO), settings, progress)
    chans = []
    for c in bundle.channels:
        a = case.array(case.reference if c == "any" else c)
        chans.append(a * mask if mask is not None else a)
    data = np.stack(chans).astype(np.float32)
    folds = settings.get("folds", {}).get(bundle.name) or bundle.default_folds
    if progress:
        progress(f"{bundle.display_name}: 推論中（{len(folds)} fold, TTA {'開' if settings.get('tta') else '關'}）…", 0.3)
    pred = bundle.build_predictor(folds=folds, tta=bool(settings.get("tta")), threads=settings.get("threads"), device=settings.get("device", "cpu"),
                                  tile_step=settings.get("tile_step"))
    seg, probs = pred.predict_single_npy_array(data, {"spacing": list(case.spacing_zyx)}, None, None, True)
    seg = np.asarray(seg)
    lm = pred.label_manager
    fg = probs[0] if lm.has_regions else 1.0 - probs[0]
    labels = remap(seg, bundle.label_map)
    if mask is not None:
        labels[~mask] = 0
    name = model_layer(bundle.name)
    case.layers[name] = labels
    case.probs[bundle.name] = np.clip(np.asarray(fg) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    secs = round(time.time() - t0, 1)
    summary = {"model": bundle.name, "folds": list(folds), "tta": bool(settings.get("tta")), "device": settings.get("device", "cpu"),
               "tile_step": settings.get("tile_step") or bundle.meta.get("tile_step_size", 0.5),
               "brain_mask": how, "seconds": secs, "voxels": {int(k): int((labels == k).sum()) for k in (1, 2, 3)},
               "bundle_version": bundle.meta.get("version", "")}
    case.log("model_run", **summary)
    if case.status == "new":
        case.status = "model_done"
    if progress:
        progress(f"{bundle.display_name}: 完成（{secs} 秒）", 1.0)
    return summary
