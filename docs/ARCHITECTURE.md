# Architecture

```
semiseg/
  app.py                 entry point (GUI, --selftest)
  labels.py              BraTS 2023 codes, colours, remapping
  io/
    sequences.py         sequence keys, filename guessing, DICOM classification wrapper
    classify.py          rule-based DICOM sequence classifier (vendored from brain-mets-seg-v2)
    dicom_scan.py        header-only scan, series grouping, slice ordering, volume reading
    registration.py      rigid Mattes-MI registration, resampling
    loader.py            Source discovery and Case construction (reference grid, registration, imported labels)
    export.py            BraTS 2023 writer + annotation JSON (no identifiers)
  core/
    case.py              Case: images, label layers, probabilities, note, status, history; workspace persistence
    workspace.py         case folders, next ID, local-only ID map
    editing.py           brush (2-D/3-D, intensity window), fill holes, delete component
    undo.py              bounding-box patch undo/redo
    lesions.py           connected-component lesion table with model confidence
  inference/
    bundle.py            model bundle format; network rebuilt from plans; CPU-first predictor
    engine.py            skull stripping decision (HD-BET), channel assembly, prediction, BraTS remap
  ui/
    main_window.py       docks: case list | viewer grid | model/edit/display/lesion/note tabs
    viewport.py          SliceView + Canvas (rendering, interaction)
    viewstate.py         shared cursor / window-level / overlay state
    import_dialog.py, export_dialog.py, settings.py, workers.py
tools/
  export_model_bundle.py nnU-Net results folder -> bundle (weights only, strict-load verified)
  package_models.py      zip bundles for distribution
  smoke_backend.py       end-to-end check without the GUI
packaging/               PyInstaller spec, Inno Setup script
.github/workflows/       tests + Windows/macOS builds + releases
```

## Data flow

1. **Discover** (`io.loader.discover`): NIfTI files by name, DICOM series by header; each becomes a `Source` with an automatic
   sequence guess. The import dialog lets the user confirm or change every assignment.
2. **Build** (`io.loader.build_case`): the reference sequence (t1c > t1n > t2f > t2w) is read and reoriented to LPS with
   `DICOMOrient` (axis permutation/flip only, no interpolation). Every other sequence is rigidly registered (Mattes MI,
   3-level, starting from scanner geometry when the volumes overlap; the start is kept if optimisation makes the match worse)
   and resampled onto the reference grid. Sequences already on that grid (BraTS inputs) are copied unchanged.
3. **Infer** (`inference.engine.run_model`): a brain mask comes from the zero background (already skull-stripped input) or from
   HD-BET; the model's channels are masked, stacked and passed to `nnUNetPredictor.predict_single_npy_array` with the reference
   spacing. nnU-Net resamples to its training spacing internally and back, so the result is on the reference grid. Output codes
   are remapped to BraTS 2023 with the bundle's `label_map`, and the foreground probability is stored for lesion confidence.
4. **Edit** (`core.editing`, `core.undo`): all edits go to the `manual` layer; model layers stay untouched for comparison.
5. **Export** (`io.export`): BraTS 2023 file layout, chosen segmentation source, annotation JSON with manual-vs-model Dice.

## Geometry

Everything of one case lives on one grid. Display orientation is derived from the LPS arrays (axial and coronal radiological,
sagittal anterior-left) and pixels are drawn with their physical aspect ratio.

## Adding a model

Train with nnU-Net v2, then
`python tools/export_model_bundle.py --model-dir <results>/<DatasetXXX>/<trainer>__<plans>__3d_fullres --name NAME --channels t1c ... --label-map 1:1,2:3 --folds 0 --out models`.
The tool refuses bundles whose weights do not load strictly into the network rebuilt from `plans.json`. Models that need a
custom architecture class (not described by the plans) are not supported by the bundle format.
