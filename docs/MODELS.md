# Model bundles

| Bundle | Inputs | Output (BraTS 2023) | Trained on | Size |
|---|---|---|---|---|
| `HD-BET` | any one sequence | brain mask (helper) | HD-BET 2.0 release (Isensee et al.), Apache-2.0 | 123 MB |
| `D007` | t1n, t1c, t2w, t2f | 1 NCR, 2 SNFH, 3 ET | BraTS 2023-MEN (944) + BraTS 2021-GLI (1251), nnU-Net 3d_fullres, fold 0 | 123 MB |
| `V2` | t1c | 1 NCR (non-enhancing core), 3 ET | brain-mets-seg-v2: 160 Yale Pretreat-MetsToBrain-Masks cases, ResEnc-L, Sensitive loss, 5 folds (40-epoch experiment schedule) | 410 MB per fold |

Notes
- `V2` has no edema class; combine it with `D007` edema through "合併" when all four sequences exist.
- `V2` label map: model label 1 (lesion without enhancement) -> 1 NCR, model label 2 (enhancing) -> 3 ET.
- The `V2` weights come from the 40-epoch experiment schedule run on the DGX (2026-12). Replace the bundle when the
  full-length models are trained; the app needs no change.
- Data licences: BraTS data terms apply to `D007` (research use); the Yale dataset is CC BY 4.0. These models are for
  research and dataset building, not for clinical use.

Speed on the CPU (this DGX, shared, 8 threads, 240x240x155): D007 one fold about 2-7 minutes with standard overlap; the
"fast" setting (tile step 0.75) needs roughly half the sliding-window patches.
