"""Zip model bundles for distribution (one zip per bundle; V2 split into fold 0 and the other folds).

    python tools/package_models.py <models_dir> <out_dir>
"""
import sys
import zipfile
from pathlib import Path


def zip_dir(files, root: Path, out: Path):
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:  # weights do not compress
        for f in files:
            z.write(f, f.relative_to(root.parent))
    print(out, round(out.stat().st_size / 1e6, 1), "MB")


def main(models_dir, out_dir):
    models, out = Path(models_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for b in sorted(p for p in models.iterdir() if (p / "model.json").exists()):
        common = [f for f in b.iterdir() if f.is_file()]
        folds = sorted(p for p in b.iterdir() if p.is_dir() and p.name.startswith("fold_"))
        if b.name == "V2" and len(folds) > 1:
            zip_dir(common + list(folds[0].rglob("*")), b, out / f"SemiSeg-model-{b.name}-fold0.zip")
            zip_dir([f for d in folds[1:] for f in d.rglob("*")], b, out / f"SemiSeg-model-{b.name}-folds1-4.zip")
        else:
            zip_dir(common + [f for d in folds for f in d.rglob("*")], b, out / f"SemiSeg-model-{b.name}.zip")


if __name__ == "__main__":
    main(*sys.argv[1:3])
