"""Model bundles: an nnU-Net v2 model reduced to what inference needs, plus a description.

<models>/<name>/model.json      what the model needs and produces (see below)
<models>/<name>/plans.json      nnU-Net plans (architecture, preprocessing)
<models>/<name>/dataset.json    nnU-Net dataset description (labels / regions, channel names)
<models>/<name>/fold_<k>/weights.pth   {"network_weights": state_dict, "inference_allowed_mirroring_axes": ...}

model.json
    name, display_name, description          shown in the program
    task                 "tumor" (segmentation shown to the user) or "brainmask" (skull stripping helper)
    channels             input sequences in nnU-Net channel order, e.g. ["t1n","t1c","t2w","t2f"] or ["t1c"];
                         "any" means one channel taken from the reference sequence
    label_map            model output label -> BraTS 2023 code, e.g. {"1": 1, "2": 3}
    brain_extracted_input  true if the model was trained on skull-stripped images
    configuration        nnU-Net configuration, e.g. "3d_fullres"
    folds, default_folds folds shipped / folds used by default on a CPU
    trainer              informative (the network is rebuilt from the plans)

The network is rebuilt from the plans (get_network_from_plans), so the custom trainer classes
used for training are not needed at inference time. tools/export_model_bundle.py checks this by
loading every state dict with strict=True.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelBundle:
    folder: Path
    meta: dict

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def display_name(self) -> str:
        return self.meta.get("display_name", self.name)

    @property
    def task(self) -> str:
        return self.meta.get("task", "tumor")

    @property
    def channels(self) -> list[str]:
        return list(self.meta["channels"])

    @property
    def folds(self) -> list[str]:
        return [str(f) for f in self.meta.get("folds", [])]

    @property
    def default_folds(self) -> list[str]:
        return [str(f) for f in self.meta.get("default_folds", self.folds[:1])]

    @property
    def label_map(self) -> dict[int, int]:
        return {int(k): int(v) for k, v in self.meta.get("label_map", {}).items()}

    def missing_channels(self, available: set[str]) -> list[str]:
        return [c for c in self.channels if c != "any" and c not in available]

    def build_predictor(self, folds=None, tta: bool = False, threads: int | None = None, device: str = "cpu", tile_step: float | None = None):
        """An nnUNetPredictor ready for predict_single_npy_array.

        tile_step: sliding-window step as a fraction of the patch (0.5 = nnU-Net default; 0.75 = fewer
        patches, roughly half the CPU time, slightly less smooth borders between patches)."""
        import os

        os.environ.setdefault("nnUNet_compile", "f")
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

        if threads:
            torch.set_num_threads(int(threads))
        plans = json.loads((self.folder / "plans.json").read_text(encoding="utf-8"))
        dataset_json = json.loads((self.folder / "dataset.json").read_text(encoding="utf-8"))
        pm = PlansManager(plans)
        cm = pm.get_configuration(self.meta.get("configuration", "3d_fullres"))
        n_in = determine_num_input_channels(pm, cm, dataset_json)
        n_out = pm.get_label_manager(dataset_json).num_segmentation_heads
        network = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import,
                                         n_in, n_out, allow_init=True, deep_supervision=False)
        params, mirror_axes = [], None
        for f in (folds or self.default_folds):
            ckpt = torch.load(self.folder / f"fold_{f}" / "weights.pth", map_location="cpu", weights_only=False)
            params.append(ckpt["network_weights"])
            mirror_axes = ckpt.get("inference_allowed_mirroring_axes", mirror_axes)
        dev = torch.device(device)
        predictor = nnUNetPredictor(tile_step_size=float(tile_step if tile_step else self.meta.get("tile_step_size", 0.5)), use_gaussian=True, use_mirroring=tta,
                                    perform_everything_on_device=dev.type != "cpu", device=dev, verbose=False,
                                    verbose_preprocessing=False, allow_tqdm=False)
        predictor.manual_initialization(network, pm, cm, params, dataset_json, self.meta.get("trainer", "nnUNetTrainer"), mirror_axes)
        predictor.network.load_state_dict(params[0], strict=True)  # fail loudly if the plans do not match the weights
        return predictor


def load_bundles(models_dir: str | Path) -> list[ModelBundle]:
    out = []
    root = Path(models_dir)
    if not root.exists():
        return out
    for mj in sorted(root.glob("*/model.json")):
        try:
            meta = json.loads(mj.read_text(encoding="utf-8"))
        except Exception:
            continue
        # folds may be installed separately (e.g. V2 fold 0 first, folds 1-4 later): use what is on disk
        present = [str(f) for f in meta.get("folds", []) if (mj.parent / f"fold_{f}" / "weights.pth").exists()]
        if not present:
            continue
        default = [f for f in (str(x) for x in meta.get("default_folds", present[:1])) if f in present] or present[:1]
        out.append(ModelBundle(mj.parent, dict(meta, folds=present, default_folds=default, folds_declared=meta.get("folds", []))))
    return out


def best_device() -> str:
    """'cuda' when an NVIDIA GPU is usable, otherwise 'cpu'.

    Apple's MPS backend is not chosen automatically: it is offered as an experimental setting
    because it has not been validated with these models."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
