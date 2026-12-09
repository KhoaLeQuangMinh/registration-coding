# Plan: train a liver registration model on synthetic data only, test it on P2I-LReg

Status: draft, 2026-12-07. Nothing in this plan has been run yet.

## 0. Goal and claim

Train a model **only on SimulationApp's synthetic data** (TotalSegmentator patients, simulated surgery, simulated
laparoscope and depth errors) and test it, never having seen a real frame, on the **P2I-LReg** in-vivo benchmark
(21 patients, 346 keyframes). The model predicts three things from a CT liver and one intraoperative point cloud:

1. the **depth scale error** of the cloud (σ),
2. the **rigid pose** of the liver in the camera frame (the camera pose),
3. the **deformation** of the liver.

Claim to test: physically simulated training data, with realistic camera and depth errors and full ground truth
(scale, pose, deformation of the hidden liver), gives a registration model that transfers to real surgery.

Comparisons (Section 8): rigid only, released PIVOTS, Self-P2IR (TMI 2025) and Vis2Reg (2026, arXiv 2607.17810),
with both papers' metrics.

### Rules that hold throughout

- **No real frame is used for training or for choosing a model.** Model selection uses the synthetic validation
  set only. If a real validation set is ever needed, it is a fixed, declared set of patients that is then
  excluded from every reported number.
- Every run is reproducible from a config file and a seed; every result table names the config and the commit.
- LLR-LUS is not part of this plan. It stays on the Mac, research-use only (Test C, later).
- Patient data and anything derived from it never enters git.

---

## 1. Phase 1: the model's interface (what goes in, what comes out)

**Done 2026-12-07: frozen as [MODEL_IO.md](MODEL_IO.md), which supersedes the tables below where they differ.**
Decisions: liver-only cloud (the real `.ply` background is a single point at the lens, removed by Self-P2IR's
loader); displacement in the CT frame, applied before the pose; the deformation's whole-liver motion goes into the
pose (Kabsch split); no scale augmentation. The tables below are the first draft, kept for the record.

### 1.1 Frames and units

- **Camera frame, OpenCV convention:** x right, y down, z forward; the lens at the origin; metres. This is the
  frame P2I-LReg's real clouds are in (after removing their stored shift, already done in `bench/p2ilreg.py`), and
  the frame Vis2Reg uses ("camera coordinates at real-world scale, no centering and normalization").
- **CT frame:** the CT liver's own frame, liver-centred, metres. (P2I-LReg's `reconstructed_mesh_world_m.obj` is
  also near-centred, in metres.)
- **The depth scale σ** is defined about the lens: `observed_cloud = σ · true_visible_surface` (each point moves
  along its own line of sight). σ > 1: the cloud is too big and too far.

### 1.2 Inputs (one sample)

| Name | Shape | Content |
|---|---|---|
| `preop_points` | (N, 3) | CT liver surface, sampled uniformly from the mesh, CT frame, m. N = 8192 (Self-P2IR) or 6000 (Vis2Reg); choose with the backbone |
| `preop_normals` | (N, 3) | outward normals of those points |
| `cloud` | (M, 3) | the intraoperative cloud: liver pixels back-projected, **PCA-scaled** (Section 2.3), camera frame, m; M = 8192 after sampling, padded by wrapping as Self-P2IR does |
| `mask` | (H, W) | the liver mask of the image |
| `K` | (3, 3) | intrinsics used to render the silhouette (Section 8.3 on which principal point) |

### 1.3 Outputs

| Name | Shape | Content |
|---|---|---|
| `log_sigma` | (1,) | predicted log depth-scale of the cloud |
| `R`, `t` | (3, 3), (3,) | CT frame → camera frame |
| `displacement` | (N, 3) | per preop point, in the CT frame, applied before the pose (MODEL_IO.md §3) |
| derived: `registered` | (N, 3) | `R · (preop + displacement) + t`, the deformed liver in the camera frame, true size |
| derived: `cloud_corrected` | (M, 3) | `cloud / σ̂`, the cloud at its estimated true size |

### 1.4 Ground truth stored per synthetic sample (targets)

| Name | Used for |
|---|---|
| `sigma_true` | scale loss; scale error metric |
| `R_true`, `t_true` | pose loss; RRE / RTE |
| `deformed_true` (N, 3), same points as `preop_points` | deformation loss; 3D error over the whole liver |
| `visible_true` (N,) | which preop points the camera saw (for visible-only metrics and losses) |
| `pixel_to_surface` (H, W) → triangle id + barycentric | exact correspondences (matching loss) |
| `cloud_clean`, `mask_clean` | ablations; noise analysis |
| `depth_true` (H, W) | noise analysis |
| sample metadata | case, stage, tilt, gas, stiffness, port, scope, intrinsics, noise draws (already in `transforms.json`) |

---

## 2. Phase 2: can the generator provide it? (checklist and fixes)

Deliverable: every row ✓, with a test for each new item, then commit SimulationApp (M6d + these changes).

### 2.1 Checklist against the current generator (SimulationApp, M6d, uncommitted)

| # | Need | Now | Work |
|---|---|---|---|
| 1 | Physical deformation: surgical stages, tilt, gas, stiffness, ligament scale | ✓ `batch.py` | |
| 2 | Supine subtraction | ✓ | |
| 3 | Full-resolution liver carried through the deformation | ✓ `deform.py` | |
| 4 | Laparoscope through ports, 0/30° scopes, varied intrinsics, round field | ✓ `ports.py` | wider overview shots? (2.2) |
| 5 | Organs in the way: gallbladder, bowel, lifted wall, falciform | ✓ `occluders.py` | |
| 6 | Surgical instruments in the view | ✗ | **postponed** (decided 2026-12-07): tools press on and deform the liver, so they come in a later step with forces. Phase 3 still measures the mask-split gap (real 32%, ours 8%) |
| 7 | Depth map with which-organ per pixel | ✓ `depth_cloud.py` | |
| 8 | Monocular depth errors (warp, edge blur, mask shift, holes filled, all pieces kept) | ✓ | |
| 9 | Scale error from the **PCA rule** | ✗ (random 0.8–1.25 now) | rule identified and reproduced on real frames (2.3: liver points + lens); implement |
| 10 | σ stored | partly (`SimulationAppView_depth_scale`) | store `sigma_true` as defined in 1.1 |
| 11 | Back-projection with the **image centre** as principal point, as P2I-LReg builds its clouds | ✗ | 2.5 |
| 12 | Everything in the **camera frame** | ✗ (CT world frame) | 2.6 |
| 13 | Pose CT → camera | ✓ (`world_to_camera` in `transforms.json`) | write `R_true`, `t_true` in the compact format |
| 14 | Deformed positions of the sampled preop points | partly (volume and surface files) | write directly (2.6) |
| 15 | Visibility per preop point | partly (seen triangles) | 2.6 |
| 16 | Pixel → surface correspondences | ✗ (only the organ id) | store triangle id + barycentric per liver pixel in the z-buffer (2.6) |
| 17 | Compact training format | ✗ (PIVOTS layout, ~57 MB per deformation) | 2.6 |
| 18 | Patient-level split of the synthetic set | ✗ | assigned in the batch config (Phase 4) |
| 19 | Runs headless on the Linux server | untested | Phase 4.1 |
| 20 | ~~Same livers through PIVOTS's generator~~ | dropped (2026-12-07) | replaced by the rigid-only ablation of our own generator (8.5) |

### 2.2 Camera distance (decision recorded)

- Keep the cameras physically placed (decided). P2I-LReg's 135 mm is an artefact of its PCA scale rule
  (Section 2.3), not a camera distance, and is not a target.
- P2I-LReg keyframes are chosen as "a global view of the liver". Our views see ~3% of the liver surface versus
  ~13%. Option, to be decided in Phase 3: wall lift 5–10 cm and favour far lens positions (measured: depth
  54–110 mm instead of 39–89 mm on s0050). Decide by the Phase 3 statistics after the PCA rule, not by the raw
  depth.

### 2.3 The PCA scale rule (as P2I-LReg / Self-P2IR, TMI 2025, Sec. III-C)

`T = σ · K⁻¹ (D ⊙ B)`. σ = σ_CT / σ_cloud, where σ_X is the spread of X projected on its own first principal axis.

**Reproduced (2026-12-07, 84 local real frames):** the spread is the **range** (max − min) along the first principal
axis, computed on the full back-projected masked depth map `K⁻¹(D ⊙ B)`: the liver pixels' points **plus every
non-liver pixel, which has depth 0 and so sits at the lens (0, 0, 0)**. With that, the stored cloud's range equals
the CT liver's range to within 0.5% (ratio median 1.005, p5–p95 1.003–1.008). Liver points only: 0.73–1.13;
standard deviation: 0.94–1.48. Checks: `scratchpad/compare/pca_variants.py`, `bgpoint.py` (all background pixels
share one point; taking it as the lens, liver points reproject onto their own pixels with the image-centre
principal point, median error 0 px). So the length matched to the CT liver runs **from the lens to the far side of
the liver**, which is why the real depth after the rule sits near 135 mm whatever the true distance, and why the
scale files correlate with depth. The stored `.ply` is shifted: the lens point sits 93–128 mm from the file's
origin, so a loader must subtract it to put the lens at the origin.

To do:
1. In `depth_cloud.py`: `scale="pca"` (default) or `"random"`. Compute σ exactly as above: all pixels of the
   image, liver pixels back-projected from the noisy depth, every other pixel at the lens; against the CT liver
   surface range; apply it **about the
   lens**; keep the monocular warp and edge errors (they act before the rule, as Depth Anything's do).
2. Store `sigma_true` = output cloud / true visible surface (same pixels), and `sigma_pca` for reference.
3. Measure the distribution of `sigma_true` on the pilot views: this is the error the model has to undo.
4. Tests: a synthetic frame whose true scene range equals the liver range gives σ = 1; doubling the depth map
   halves σ; the rule recovers the stored σ on a real frame (the 0.5% check above, as a regression test in
   `registration-coding`).

### 2.4 Instruments — postponed

Decided 2026-12-07: not in this round. A tool touching the liver also pushes it, so tools belong with a later
step that models their forces. Until then the synthetic masks have fewer splits than the real ones (8% vs 32%);
Phase 3 reports this gap, and the evaluation notes it.

### 2.5 Principal point

`bench/p2ilreg.py` found that P2I-LReg clouds are back-projected with the **image centre**, not the calibrated
principal point. Our noisy cloud should be back-projected the same way (the true camera still has its offset
principal point). Small change in `noisy_cloud`; a test that a centred camera gives identical clouds.

### 2.6 Compact training format (new export, alongside the PIVOTS layout)

One `.npz` per sample (target < 1 MB), plus one shared file per deformation and one per case:

```
<dataset>/cases/<case>.npz             preop mesh (vertices, triangles, CT frame), uniform surface samples + normals
<dataset>/deformations/<k>.npz         deformed full surface (camera-independent), metadata of the draw
<dataset>/samples/<index>.npz          cloud (camera frame, PCA-scaled, noisy), mask, K (true and image-centre),
                                       R_true, t_true, sigma_true, visible_true, pixel_to_surface,
                                       cloud_clean, depth_true (float16), seeds
<dataset>/index.parquet                one row per sample: case, split, stage, tilt, gas, E, nu, scale, port,
                                       scope, fov, liver share of image, visible share, sigma_true, ...
```

Writes in the camera frame; `deformed_true` is computed on demand from the deformation file and the pose. A
loader in `registration-coding` reads it; a tiny reader in SimulationApp tests the round trip.

---

## 3. Phase 3: is the synthetic data close to the real data? (pilot)

Deliverable: a report (`out/quality/pilot/`) with the numbers, the panels and the go / no-go decision for the
large batch.

### 3.1 Pilot data

3 TotalSegmentator cases already prepared or quick to prepare (s0050 + 2), 20 deformations each, 10 views each:
600 samples. Runs on the Mac (small) or on the server once Phase 4.1 is done.

### 3.2 Measurements, synthetic vs the 84 local real frames (later all 346 on the server)

Extend `scratchpad/compare` into `registration-coding/quality/` (real side reads P2I-LReg, synthetic side reads
the compact format). Per frame / view:

| Measure | Real now | Synthetic now | Comparable after the PCA rule? |
|---|---|---|---|
| Liver share of the image | 50% | 41% | yes |
| Mask in one piece | 68% | 92% | yes (instruments) |
| Patch length / whole-liver length (principal axis) | 0.73–1.13 | to measure | yes: this is what the PCA rule fixes |
| Median depth after the PCA rule | 116–177 mm | to measure | **yes, both scaled the same way** |
| Depth span within the frame | ~50 mm | ~36 mm | yes |
| Visible area share of the liver | 13% | 2.8% | yes (in true-size units for ours) |
| Local roughness | ~0.1 mm | ~0.2 mm | yes |
| Field of view | 65° (calibrated) | 55–95° | by design wider |
| σ_PCA / σ_true (the inflation) | unknown | to measure | ours only |

Plus deformation magnitude per stage against the literature (anterior surface 7.7–12.6 mm, Heiselman 2018; ours
stage 1 6.4 mm mean).

### 3.3 Visual check

Side-by-side panel of 24 random real and 24 random synthetic frames: mask, cloud seen from the camera, cloud seen
from the side. Shuffle the order and check whether real and synthetic can be told apart at a glance.

### 3.4 Optional: a domain classifier

Train a small point-cloud classifier to separate real from synthetic clouds (real: 5 patients, held out from all
testing of this classifier only). Accuracy near 50% is the goal; the features it relies on show what differs.

### 3.5 Go / no-go

Proceed when, for each measure marked "yes" above, the synthetic median lies within the real 25th–75th
percentile range, or the difference is explained and accepted in writing. Otherwise fix (camera spread,
instruments, noise) and repeat 3.1–3.4.

---

## 4. Phase 4: TotalSegmentator and the large batch

### 4.1 Server setup (gpu-a240)

- Everything under `/data/khoalq` (`/home` is 99% full).
- Commit and push SimulationApp (M6d + Phase 2), clone to `/data/khoalq/SimulationApp`.
- Environment: check the existing `sofa` conda env; otherwise a new env with SOFA v26.06 (Linux build),
  numpy 1.26, gmsh, pyvista (headless); no GUI packages needed for `simapp batch`. Make PySide6/pyvistaqt optional
  in `pyproject.toml`.
- `SOFA_ROOT` set for the server; cache in `/data/khoalq/simapp_cache`.
- Smoke test: prepare s0050, one deformation, one view, compare the files with the Mac's (same seed).
- Use a fraction of the 32 cores (shared machine): start with 12 workers, check memory per worker.

### 4.2 Download

TotalSegmentator v2.0.1 (1,228 CTs, 117 structures, 23.6 GB zip, CC BY 4.0; cite Wasserthal et al. 2023):
Zenodo record 10047292 (Dropbox mirror offered there) or Academic Torrents. Download to
`/data/khoalq/totalsegmentator/`, verify the checksum, unzip, keep the zip until the unzip is verified.

### 4.3 Case selection (script, reproducible list)

Keep a case when:
- the liver is complete (no liver voxel on the scan's border), volume 0.9–3.0 L;
- the lungs' bases, the right kidney, the IVC, the portal vein, the ribs and L3/L4 are present (needed for the
  diaphragm, supports and ports);
- slice thickness ≤ 3 mm;
- the liver mask is one main piece (no large segmentation errors).

Record the reasons for every exclusion. Then prepare every kept case (`simapp prepare`, Final), save a QC image
per case (support regions, diaphragm, container, umbilicus), and review them quickly; drop failures with a note.
A case whose preparation fails (e.g. s0483: the smoothed liver surface crosses itself at a 4–6 mm thin edge, so
gmsh cannot fill it) is **dropped, not repaired** (decided 2026-12-08: we can afford to lose a few); its error is recorded
with the other exclusion reasons. First run (2026-12-08): 478 of 1,228 cases pass the checks above.
Aim: 120–200 usable cases. Spread liver shapes: report the distribution of liver volume and principal-axis
lengths against the 21 P2I-LReg livers.

### 4.4 Split by patient

80% train, 10% validation, 10% synthetic test, by case, fixed in a file committed with the configs.

### 4.5 Batch size and budget

**Decided 2026-12-07: about 40,000 training images in total**, the same amount Self-P2IR's released training
loads (about 1,900–2,350 renders per patient × 21 patients). Spread over our TotalSegmentator livers, e.g. 20 livers
× 2,000 images (deformations × views per liver to be set from the pilot). Note for the paper: Self-P2IR's
synthetic images are renders of the test patients' own livers; ours never include the test livers.
Measure in the pilot: minutes per deformation, MB per sample (compact format). Keep the PIVOTS layout off for the
big batch.

### 4.6 ~~The same livers through PIVOTS's generator~~ — dropped

Decided 2026-12-07: not needed for the main claim (a model trained on our synthetic data only, zero-shot against
published numbers). The question "does our physics matter, or would any synthetic data do?" is answered more
cheaply by the rigid-only ablation of our own generator (Section 8.5). Revisit only if a reviewer asks.

### 4.7 Monitoring

`simapp batch run` logs, manifest, failures; a daily check of disk use. Re-run failures once; investigate if the
failure rate is above 2%.

---

## 5. Phase 5: quality check of the large batch

Repeat Phase 3 on a random 2,000-sample subset of the large batch, plus:
- coverage plots: stage, tilt, gas, stiffness, port, scope, FOV, σ, visible share (no empty corners);
- integrity: every sample loads, no NaN, `R_true` orthonormal, deformed positions within plausible limits,
  `pixel_to_surface` consistent with `cloud_clean` (< 0.5 mm);
- a "rendered = mask" test: rendering `deformed_true` with `K_true` reproduces `mask_clean` (Dice > 0.99).

---

## 6. Phase 6: the model and its training code

Location: `registration-coding/model/` (new), with `configs/`, `data/`, `nets/`, `losses/`, `train.py`,
`evaluate.py`, tests in `tests/`.

### 6.1 Backbone (decision needed)

| Option | Rigid part | Deformation | For | Against |
|---|---|---|---|---|
| A. Self-P2IR based | Lepard-style matcher (KPConv + transformer + SVD), as Self-P2IR's Φ | replace NDP (per-sample optimisation, 500 iterations) with a learned displacement decoder | proven rigid part on this data; their renderer and losses exist | old stack: Python 3.8, PyTorch 1.10 + CUDA 11.1, compiled KPConv wrappers, PyTorch3D |
| B. PIVOTS based | add a pose and scale head | PIVOTS's displacement network | modern code; already benchmarked in `bench/` | no rigid part; needs rough alignment |
| C. GeoTransformer based (as Vis2Reg's rigid seed) | GeoTransformer matching + robust estimator | implicit displacement field | strongest published rigid seed | new code to integrate |

**Decided 2026-12-07: option A** (Self-P2IR based), after a spike that runs Self-P2IR's released weights on
P2I-LReg on the server (should reproduce Dice ≈ 79).

How Self-P2IR deforms (checked in `models/mynetwork.py`, `models/NDP_deform.py`): for every frame a new NDP is
created and fitted to that frame's cloud by up to 500 Adam steps per level (Chamfer loss), then discarded; a learned
"structure adaptor" weights the fitted flow per point. Only the pose network and the adaptor are learned.

Our model replaces this with a **learned deformation network** trained on our true deformations (the point of our
data). **Its design is still to be discussed in depth** before Phase 6. Self-P2IR's per-frame NDP stays as a
comparison row. Test-time optimisation on real frames (open question C) only arises if NDP refinement is added
later; not needed for the main model.

Scale head: a small MLP on the global features of the cloud and the CT liver, predicting log σ. Applied before
the matcher: the cloud is divided by σ̂ about the origin, then matched.

### 6.2 Losses

Supervised (synthetic only):

| Loss | Definition | Initial weight |
|---|---|---|
| Scale | `|log σ̂ − log σ_true|` | 1.0 |
| Matching | focal loss on the match matrix with the true correspondences (as Self-P2IR's Φ) | 1.0 |
| Pose (point form) | mean ‖(R̂ p + t̂) − (R p + t)‖ over preop points | 1.0 |
| Deformation | mean ‖registered − deformed_true‖ over all preop points (hidden ones included); also reported on visible points | 1.0 |

Self-supervised (computable on real data too; kept so the model stays consistent with what it sees):

| Loss | Definition | Initial weight |
|---|---|---|
| Silhouette | BCE + Dice between the rendered `registered` and the mask (differentiable rasteriser) | 1.0 |
| Observation → model Chamfer | one-way, `cloud_corrected` → `registered` (Vis2Reg's L3D) | 0.5 |
| Visible-domain Chamfer | symmetric, mask-gated visible model points ↔ `cloud_corrected` | 1.0 |

Regularisers: displacement magnitude 0.1, k-NN smoothness 0.1, k-NN distance preservation 0.3 (Vis2Reg's values
as a start).

### 6.3 Data loader

- Synthetic: the compact format; sampling to N/M points; augmentation: jitter 2 mm, point dropout, random
  in-plane roll of the image (camera frame stays consistent).
- Real (evaluation only): an adapter from P2I-LReg to the same input dict, reusing `bench/p2ilreg.py`
  (cloud shift removed, mm → m, PCA-scaled cloud as given, mask, K).
- Both produce identical keys; a test feeds one of each through the model.

### 6.4 Tests before any long training

1. Losses are zero when the prediction is the ground truth.
2. Overfit 16 samples to near-zero loss.
3. A synthetic sample and a real frame both run end to end.
4. Rendering check: the rendered ground truth matches the mask (Phase 5).

---

## 7. Phase 7: training (both stages on synthetic data)

| Stage | Trains | Losses | Schedule (start) | Selection |
|---|---|---|---|---|
| 1 | scale head + rigid matcher | scale, matching, pose | as Self-P2IR's Φ: 120 epochs, SGD, lr 1e-4 | synthetic validation: RRE, RTE, scale error |
| 2 | deformation decoder (rigid frozen, then optionally unfrozen at a low rate) | deformation, silhouette, Chamfers, regularisers | 80 epochs, Adam/AdamW, lr 1e-4–3e-4, cosine | synthetic validation: 3D error over the whole liver, Dice |

- Fixed seeds; 3 seeds for the final runs; mean ± std reported.
- Log every loss term separately; save the config, commit and data index with each checkpoint.
- Checkpoint selection on the synthetic validation set only (rule in Section 0).
- Optional later, reported separately: stage 3, self-supervised fine-tuning on real training folds (as Self-P2IR
  and Vis2Reg do). Not part of the main zero-shot claim.

---

## 8. Phase 8: evaluation on P2I-LReg

### 8.1 Test sets

1. **All 21 patients, 346 frames, zero-shot** (main result).
2. **The 5 patient-level folds (12/4/5)** used by Self-P2IR and Vis2Reg: report our model on each fold's test
   patients, so the table lines up with theirs. To do: obtain the exact fold lists (the release's
   `train_real.txt` / `test_real.txt` encode one split; check all 21 on the server, ask the authors if needed).
3. **The synthetic test set** (held-out TotalSegmentator cases), for the 3D metrics.

### 8.2 Metrics, both papers' way

| Metric | Self-P2IR way (reproduced in `bench/p2ilreg.py`) | Vis2Reg way |
|---|---|---|
| Dice (%) | `dice_p2i`: silhouette of the deformed model rendered about the cloud's bounding-box centre, scaled by 1/scale, calibrated K, smooth 1 | rasterised registered silhouette vs liver mask (primary metric) |
| Chamfer | `cd_p2i`: 1000 · mean(d1² + d2²), squared distances in metres, symmetric, 8192 points (not mm) | one-way observation → model Chamfer (L3D), mm, averaged over views |
| Rigid (synthetic) | RRE, RTE, inlier ratio, feature-match recall, registration recall | RRE (°), RTE (mm) |

Plus our geometrically consistent versions (`dice`, `cd_mm`, `cd_view_mm` in `bench/`), and on synthetic data:
scale error, 3D error over the whole liver and over hidden parts.

To check before reporting: (a) whether Vis2Reg's Chamfer uses squared distances; (b) Vis2Reg's main numbers
use **3-frame multi-view input** by default; our model is single-frame, so compare with their single-frame
number if they report one, otherwise state the difference in the table.

### 8.3 Rendering for Dice

Our model outputs the liver at true size in the camera frame; the projected silhouette is the same as for the
PCA-scaled version (scaling about the lens keeps projections). Render with (a) the calibrated K, as both papers,
and (b) the principal point the cloud was built with (image centre), as `bench/` explains.

### 8.4 Baselines in the same table

| Method | Source |
|---|---|
| Rigid only (shared FPFH + RANSAC + ICP, `bench/rigid.py`) | run |
| PIVOTS v5 released | run (`bench/pivots.py`) |
| Self-P2IR | published (Dice 78.89 ± 6.76, CD 2.97 ± 1.06); reproduce with released weights if possible |
| Vis2Reg | published (Dice 92.60 ± 7.24, CD 1.43 ± 1.26; 3-frame input) |
| GeoTransformer, DPF, PointSetReg | published in Vis2Reg's table |

### 8.5 Ablations (all zero-shot on P2I-LReg)

| Run | Change | Question |
|---|---|---|
| Ours | full | |
| Rigid-only | our generator with the physics off (no deformation), same livers, cameras, noise and size | does the simulated deformation help? |
| No-scale | without the scale head | does predicting σ help? |
| Random-scale | random 0.8–1.25 instead of the PCA rule | does matching the test-time rule help? |
| Supervised-only | without the self-supervised losses | do they help transfer? |
| Liver count | 25 / 50 / 100 / all training cases | how many patients are needed? |
| No-instruments | without tools in the views | does occlusion realism matter? |

### 8.6 Reporting

Mean ± std per metric; per-patient boxplots; paired Wilcoxon tests against each run baseline on the same frames;
failure gallery (worst 10 frames per method, with the reason). All numbers regenerated by one script from the
saved predictions.

---

## 9. Order, dependencies and rough durations

| Phase | Depends on | Rough time |
|---|---|---|
| 1 Interface | – | 1–2 days |
| 2 Generator fixes + commit | 1 | 4–6 days |
| 4.1 Server setup | 2 committed | 1–2 days (can overlap with 3) |
| 3 Pilot quality | 2 | 3–4 days |
| 6.1 Backbone spike (Self-P2IR on the server) | 4.1 | 3–5 days (can overlap with 3) |
| 4.2–4.7 Download, selection, large batch | 3 go | 1–2 weeks (mostly compute) |
| 5 Batch quality | 4 | 2 days |
| 6 Model code + tests | 1, 6.1 | 2–3 weeks |
| 7 Training | 5, 6 | 1–2 weeks |
| 8 Evaluation + ablations | 7 | 1–2 weeks |

## 10. Open decisions

1. ~~Backbone~~ — option A decided 2026-12-07 (spike still to run). **New: the learned deformation network's design (6.1), to be discussed in depth.**
2. Wider overview shots (2.2), after the pilot.
3. ~~The PCA spread measure (2.3)~~ — settled 2026-12-07: range, on the whole depth map (reproduced within 0.5%).
4. ~~Fold lists~~ — use the per-patient `train_real.txt` / `test_real.txt` (each patient is all-train or all-test); report all 21 patients and that split's test patients.
5. ~~Batch size~~ — about 40,000 images (4.5); the split into livers × deformations × views after the pilot.

## 11. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Synthetic livers differ from HCC livers (cirrhosis, resections, tumours) | poor transfer | many varied cases; check the shape distribution (4.3); the liver-count ablation |
| Our physics is wrong in ways that matter | the model learns simulator habits | self-supervised losses; the rigid-only ablation; report honestly |
| The rendering/metric details differ from the papers | numbers not comparable | reproduce their metric code exactly (`bench/`); report both versions |
| Self-P2IR's old software stack does not build on the server | delay | Docker/conda with CUDA 11.1; fall back to option B or C |
| Shared server load | slow batch | modest worker count; run overnight; measure first |
| Vis2Reg uses 3 frames, we use 1 | unfair comparison | state it; consider a multi-frame variant later |

## References

- Zhou et al., Landmark-Free Preoperative-to-Intraoperative Registration in Laparoscopic Liver Resection, IEEE TMI
  2025 (Self-P2IR, P2I-LReg). Code: `Project_Synthetic/Self-P2IR`.
- Feng et al., Vis2Reg: Visibility-Aware Landmark-Free Geometric 3D–2D Registration for Liver Laparoscopy,
  arXiv 2607.17810, 2026.
- Liu et al., PIVOTS, Medical Image Analysis 2026. Code: `Project_Synthetic/PIVOTS`.
- Wasserthal et al., TotalSegmentator, Radiology: AI 2023; dataset v2.0.1, Zenodo 10047292.
- Heiselman et al., J Med Imaging 2018 (laparoscopic surface deformation).
