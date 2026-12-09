# bench: our registration benchmark

Purpose: score a registration method (first: the released PIVOTS model; later: models trained on our own
synthetic data) the same way every time, with numbers comparable to the published papers.

| Test | Data | Ground truth | Metrics | Where it runs | Status |
|---|---|---|---|---|---|
| A (`test_a.py`) | our pipeline's samples (real livers, simulated deformation) | full 3D movement of every point | PRD, MED, RMSE in mm (PIVOTS paper, Sec. 4.2) | here | prototype only, not for publication |
| B (`test_b.py`) | P2I-LReg in-vivo frames (21 patients, 344 frames) | liver mask + depth point cloud | Dice and CD, both as Self-P2IR computes them and in a geometrically consistent form | Kaggle (`kaggle_test_b.py`) | baseline done 2026-11-28; reference rigid transforms in `out/bench/test_b_kaggle_v3/results.json` |
| C (`test_c.py`) | LLR-LUS (4 patients, 46 images) | tracked-ultrasound tumour | official TRE (mm) and IC (`lus_eval/score.py`) | here only (research-use data) | |

## Rules that keep results comparable

- **One shared rigid step** (`rigid.py`: FPFH + RANSAC + ICP, fixed parameters and seed) runs before every
  method on the real tests. PIVOTS and similar methods only do the non-rigid part; a method that also does the
  rigid part is reported both with its own rigid result and after the shared step.
- **"Rigid only"** (the shared step alone) is always reported: a method has to beat it to add anything.
- **The released PIVOTS model runs through its own code**, pinned to PIVOTS commit 045b736, weights
  `pivots_v5`: `pivots.py` mirrors its inference loader (`LaparoscopicDataset.__getitem__`) step by step
  (verified bit-identical on the preop side) and uses its Gaussian-kernel interpolation. Three changes, each
  needed for a fair or reproducible result:
  1. **Normals.** The released loader computes the preop surface normals before resampling the surface, then
     pairs resampled points with those normals by index; resampling reorders points, so most points get another
     point's normal (0% correct on the P2I-LReg models), and the loader crashes when resampling adds points
     (LLR-LUS patient 2). `PIVOTS v5` computes the normals on the resampled points; `PIVOTS v5 (as released)`
     keeps the bug, for comparison with others who run the released script.
  2. **Closed surface.** An open preop surface is closed first (the adapter's `fill_holes`): PIVOTS makes its
     internal points with an inside test that silently returns none on an open surface. Only PIVOTS's input
     is closed; scoring uses the original model.
  3. **Seeding.** The intraop subsample (2500 points, `vtkMaskPoints`) is unseeded in the released code, so two
     runs differ. We seed it (`intraop_seed`). This matters: on a small view (liver 11 in Test A, 20% of the
     surface visible) MED ranges 14-25 mm over 8 subsamples, while large views vary by about 1 mm. Final
     numbers should average several seeds.

## Test B: what "comparable with P2I-LReg" means

Reproduced from Self-P2IR's code (`tester.py`, `datasets/dataset.py`, `lib/loss.py`):

- `dice_p2i`: Dice (%) between the annotated mask and the deformed model's silhouette, rendered their way:
  about the raw cloud's bounding-box centre, scaled by 1/scale, with the **calibrated** camera matrix; smooth 1.
- `cd_p2i`: their "CD (mm)" is `1000 * mean(d1^2 + d2^2)` over 8192 sampled points per side, where d are
  nearest-neighbour distances in metres and the CUDA Chamfer returns them **squared**. It is not millimetres.
- Frames: every frame listed in a patient's `test_real.txt` / `train_real.txt` (the union of their five test folds).

Two problems found in the dataset/protocol, reported alongside:

- The P2I-LReg clouds were back-projected with the principal point at the **image centre**, while Self-P2IR
  renders with the **calibrated** one (up to 150 px apart, e.g. patient 10). `dice` uses the principal point the
  cloud was built with (fitted from the cloud's own pixels).
- `cd_mm` (mean of the two directional nearest-neighbour distances) and `cd_view_mm` (cloud -> model only) are
  real millimetres.

Reproducibility:

- **The rigid step is frozen.** Open3D's RANSAC is repeatable on one machine but not across machines (the same
  frame gave Dice 63.0 on Kaggle vs 64.4 on a Mac). Every "rigid only" row saves its 4x4 `rigid_transform`; the
  reference run's `results.json` is the frozen rigid input, and later methods run with
  `--rigid-from <reference results.json>`, so they see bit-identical rigid alignments on any machine.
- Image size is per frame: patient 05 is 2160 x 3840 (Self-P2IR special-cases it), the rest 1080 x 1920.
- Frames that fail to load are listed in `results.md`, never silently dropped. Library versions are recorded in
  `results.json` (Kaggle pins open3d 0.20.0 and vtk 9.7.2, as used locally).

Baseline (2026-11-28, all 344 listed frames, 21 patients, 0 failures; mean ± std over frames):

| Method | Dice P2I (%) | CD P2I | Dice (%) | CD (mm) | CD visible (mm) |
|---|---|---|---|---|---|
| rigid only | 56.50 ± 8.80 | 3.15 ± 1.40 | 59.58 ± 8.15 | 24.08 ± 5.04 | 4.74 ± 2.06 |
| PIVOTS v5 | 58.59 ± 8.43 | 2.12 ± 1.34 | 61.86 ± 8.47 | 20.45 ± 5.17 | 6.25 ± 3.50 |
| PIVOTS v5 (as released) | 59.15 ± 8.08 | 1.86 ± 1.12 | 62.56 ± 7.65 | 19.11 ± 4.86 | 5.81 ± 2.77 |

The patients' frame lists hold 344 frames (the paper states 346).

Their reported numbers (Table II, five-fold): Self-P2IR Dice 78.89 ± 6.76, CD 2.97 ± 1.06; GeoTransformer
71.16 ± 6.46, CD 3.43 ± 0.96. Note: they report per-fold means; we report the mean over all frames.

## Test C: how the intraop clouds are made

As P2I-LReg made theirs: Depth Anything **V1 Large**, depth = 1 / output (P2I-LReg's clouds correlate -0.87 to
-0.98 with the raw inverse-depth output; no V1 size reproduces them exactly, so this is the closest available
recipe), liver pixels from the hand-drawn masks, scale from the principal-axis extents (preop / cloud).
Differences, both needed for a metric camera frame: pixels are undistorted (LLR-LUS has lens distortion), and
the cloud is scaled about the camera centre. The tumour is moved with the liver (rigid, then the method's
deformation) and written as `<method>/PatientN/<image>.stl` in OpenGL camera axes, mm, then scored by
`lus_eval/score.py`. All outputs stay in `dataset/lus-evaluation/results/bench/` (git-ignored).

**Known limitation (first run, 2026-11-27): the input clouds, not the registration, dominate the TRE.**
Rigid only 68.7 mm, PIVOTS 71.8 mm, Koo et al. 23.0 mm. Against the ultrasound ground truth, the clouds sit
at the wrong depth and size (patient 4: tumour truly at 75-81 mm, placed at 135-197 mm). Two reasons in the
P2I-LReg recipe: the PCA scale stretches a partial view to the whole liver's length (too large, too far), and
1/output of an affine-invariant inverse-depth model exaggerates the far side. Until the depth/scale step is
improved, Test C compares methods on equally bad inputs; it does not yet measure registration quality.

## Run

```bash
python -m bench.test_a --samples ../nonrigid-data-generation-pipeline/data/nonrigid_real_v3
python -m bench.test_b --root dataset/liver-registration --max-frames 2          # local smoke test
python -m bench.kaggle_test_b --user <kaggle user> --push                        # full Test B on Kaggle
python -m bench.test_b --root <P2I-LReg> --rigid-from <reference results.json>   # a new method, same rigid inputs
python -m bench.test_c                                                           # LLR-LUS, local only
```

Requires the PIVOTS repository next to this one (`../PIVOTS`, or set `PIVOTS_REPO`).
