# Model bundles

| Bundle | Inputs | Output (BraTS 2023) | Trained on | Size |
|---|---|---|---|---|
| `HD-BET` | any one sequence | brain mask (helper) | HD-BET 2.0 release (Isensee et al.), Apache-2.0 | 123 MB |
| `D007` | t1n, t1c, t2w, t2f | 1 NCR, 2 SNFH, 3 ET | BraTS 2023-MEN (944) + BraTS 2021-GLI (1251), nnU-Net 3d_fullres, fold 0 | 123 MB |
| `V2` (default) | t1c | 1 NCR (non-enhancing core), 3 ET | brain-mets-seg-v2 `acq_f0`: 160 Yale Pretreat-MetsToBrain-Masks cases, ResEnc-L, Sensitive loss with acquisition-profile augmentation, fold 0 (40-epoch experiment schedule) | 410 MB |
| `V2-ENS` (optional) | t1c | 1 NCR, 3 ET | brain-mets-seg-v2 5-fold ensemble (Dataset513, same 160 cases, Sensitive loss, no acquisition augmentation); runs all 5 folds | 5 x 410 MB |

Why `V2` is `acq_f0` (since 0.2.0): in the 2026-12-15 evaluation on 20 held-out in-house cases (68 lesions) it was the best
single model, sensitivity 0.853 at 2.75 false positives per case (out-of-sample calibrated 0.838 at 2.2), and it did not get
worse on the 40-case public validation set. `V2-ENS` reaches the highest sensitivity at the screening point (0.912) but with
about 6 false positives per case and five times the run time, so it is offered as an optional screening model. With 20 cases
the 95% confidence intervals are about +/-0.08 wide, so the ranking is a trend, not a proven difference.

Notes
- `V2` and `V2-ENS` have no edema class; combine it with `D007` edema through "合併" when all four sequences exist.
- `V2` label map: model label 1 (lesion without enhancement) -> 1 NCR, model label 2 (enhancing) -> 3 ET.
- "合併" uses the `V2` result, or the `V2-ENS` result when `V2` has not been run on the case.
- The `V2` weights come from the 40-epoch experiment schedule run on the DGX (2026-12). Replace the bundle when the
  full-length models are trained; the app needs no change.
- Data licences: BraTS data terms apply to `D007` (research use); the Yale dataset is CC BY 4.0. These models are for
  research and dataset building, not for clinical use.

Speed on the CPU (this DGX, shared, 8 threads, 240x240x155): D007 one fold about 2-7 minutes with standard overlap; the
"fast" setting (tile step 0.75) needs roughly half the sliding-window patches.
