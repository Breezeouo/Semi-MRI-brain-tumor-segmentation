"""Make a SemiSeg model bundle from a trained nnU-Net v2 model folder.

    python tools/export_model_bundle.py --model-dir <nnUNet_results>/DatasetXXX/<trainer>__<plans>__3d_fullres \
        --name V2 --display-name "V2 腦轉移 (t1c)" --channels t1c --label-map 1:1,2:3 --folds 0 1 2 3 4 --default-folds 0 \
        --out models

Only the network weights are kept (no optimizer state), which shrinks each fold to about a third.
Every fold is loaded with strict=True into the network rebuilt from plans.json, so a bundle that
is written is guaranteed to run in the app without the training code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--display-name", default=None)
    ap.add_argument("--description", default="")
    ap.add_argument("--channels", nargs="+", required=True, help='sequence per nnU-Net channel, e.g. t1n t1c t2w t2f, or "any"')
    ap.add_argument("--label-map", required=True, help="model label -> BraTS 2023 code, e.g. 1:1,2:2,3:3")
    ap.add_argument("--folds", nargs="+", required=True)
    ap.add_argument("--default-folds", nargs="+", default=None)
    ap.add_argument("--task", default="tumor", choices=["tumor", "brainmask"])
    ap.add_argument("--no-brain-extraction", action="store_true", help="the model was trained on images WITH skull")
    ap.add_argument("--configuration", default="3d_fullres")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--version", default="1")
    ap.add_argument("--out", default="models")
    a = ap.parse_args(argv)

    import torch

    src = Path(a.model_dir)
    dst = Path(a.out) / a.name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in ("plans.json", "dataset.json"):
        shutil.copy2(src / f, dst / f)
    trainer = None
    for fold in a.folds:
        ck = torch.load(src / f"fold_{fold}" / a.checkpoint, map_location="cpu", weights_only=False)
        trainer = trainer or ck.get("trainer_name")
        (dst / f"fold_{fold}").mkdir()
        torch.save({"network_weights": ck["network_weights"], "inference_allowed_mirroring_axes": ck.get("inference_allowed_mirroring_axes"),
                    "trainer_name": ck.get("trainer_name"), "source_checkpoint": a.checkpoint},
                   dst / f"fold_{fold}" / "weights.pth")
    label_map = dict(kv.split(":") for kv in a.label_map.split(","))
    meta = {"name": a.name, "display_name": a.display_name or a.name, "description": a.description, "task": a.task,
            "channels": a.channels, "label_map": label_map, "brain_extracted_input": not a.no_brain_extraction,
            "configuration": a.configuration, "folds": a.folds, "default_folds": a.default_folds or a.folds[:1],
            "trainer": trainer, "version": a.version, "format": "semiseg-bundle-1"}
    (dst / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # verification: every fold must load strictly into the plans-built network
    from semiseg.inference.bundle import ModelBundle

    b = ModelBundle(dst, meta)
    for fold in a.folds:
        b.build_predictor(folds=[fold])
    sizes = {f: round((dst / f"fold_{f}" / "weights.pth").stat().st_size / 1e6, 1) for f in a.folds}
    sha = {f: hashlib.sha256((dst / f"fold_{f}" / "weights.pth").read_bytes()).hexdigest()[:16] for f in a.folds}
    meta["weights_sha256_16"] = sha
    (dst / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"bundle {dst}: folds {a.folds}, MB {sizes}, verified (strict load)")


if __name__ == "__main__":
    main()
