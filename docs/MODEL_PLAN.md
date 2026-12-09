# Model plan: scale, rigid pose and a learned deformation (v1)

Status: **proposal, 2026-12-09, nothing implemented.** It fills in the deformation design that
`PLAN_SYNTH_TO_REAL.md` §6.1 left "to be discussed in depth", and keeps the interface frozen in `MODEL_IO.md`
(inputs §4, σ §5, outputs §7). Where this plan and those documents differ, the differences are listed in Section 11.

---

## 0. Summary

One model, three parts, run in this order on one laparoscope frame:

```
A. scale head        cloud + preop  →  σ̂              cloud shrunk/grown about the lens: c' = c / σ̂
B. rigid matcher     c' + preop     →  R̂, t̂           (Self-P2IR's pose network, CT → camera)
   bridge            q = R̂ᵀ(c' − t̂)                    cloud moved into the CT frame, cleaned, FPS to 1,024 points
C. deformation       q + preop      →  d̂ per preop point   (PIVOTS-style decoder, trained from scratch on our data)
   output            registered = R̂ (x + d̂) + t̂        deformed liver, camera frame, true size
```

A and B are trained first (stage 1), then frozen. C is trained on their outputs (stage 2). C is the new part: it
**learns** the deformation from our simulations instead of fitting it per frame as Self-P2IR does.

---

## 1. Goal and constraints

- Learn the liver's shape change d (MODEL_IO §3, the Kabsch split) from biomechanical simulations, including the
  hidden part of the liver, and test zero-shot on P2I-LReg.
- Input is a monocular-style cloud: PCA-scaled, wrong in size by an unknown σ, noisy, covering a small patch of
  the liver (synthetic 2.8%, real 13% of the surface; `PLAN_SYNTH_TO_REAL.md` §3.2).
- Outputs exactly as MODEL_IO §7: log σ, R, t, displacement (8192 × 3, CT frame).
- Stage 1 must run in Self-P2IR's stack (Python 3.8, PyTorch 1.10, compiled KPConv wrappers). Stage 2 should run
  in our modern stack (`reg` env on gpu-a240, PyTorch 2).

---

## 2. Why this design

| Option for the deformation | Used by | Fit for us |
|---|---|---|
| Per-frame optimisation (NDP) | Self-P2IR | learns nothing about the hidden liver; slow. **Comparison only** |
| Multi-scale point decoder with cross-attention both ways, supervised on simulated displacements | PIVOTS (MedIA 2026) | **chosen**: takes two roughly aligned point sets, outputs a displacement per preop point, trained on simulations like ours, built to infer hidden regions from a partial view |
| Implicit field (SIREN) | Vis2Reg | good but designed for self-supervision; no multi-scale propagation. Possible later final head |
| Voxel U-Net | V2S-Net, Brunet 2019 | grids lose resolution; Brunet is per patient |
| Single-scale transformer | DefTransNet | a subset of PIVOTS's idea |
| PCA deformation prior | DINE | needs the same vertex numbering on every liver; ours differ. Later, if needed |

PIVOTS has no rigid part and needs rough alignment. Self-P2IR's rigid part provides exactly that. The two meet at
the bridge (Section 4.4), and only point coordinates cross it, so the two stacks stay separate.

---

## 3. Data flow

```
 INPUTS (one sample)
 ┌─────────────────────────────────┐        ┌────────────────────────────────────────┐
 │ Preop liver (from CT)           │        │ Intraop (one frame)                     │
 │ x_i      8192×3  CT frame, m    │        │ c_j   8192×3  camera frame, PCA-scaled  │
 │ normals  8192×3, mesh faces     │        │ mask B  H×W,   K  3×3                   │
 └───────────────┬─────────────────┘        └────────────────────┬───────────────────┘
                 │                                               │ clean: duplicates out, outliers out
                 │            ┌──────────────────────────────────▼──┐
                 ├───────────►│ A. SCALE HEAD → log σ̂                │
                 │            └──────────────────┬──────────────────┘
                 │                               │  c' = c / σ̂   (about the lens)
                 │            ┌──────────────────▼──────────────────┐
                 ├───────────►│ B. RIGID MATCHER → R̂, t̂  (CT→camera) │
                 │            └──────────────────┬──────────────────┘
                 │                               │  q = R̂ᵀ(c' − t̂) → FPS to 1,024 points
                 │            ┌──────────────────▼──────────────────┐
                 └───────────►│ C. DEFORMATION DECODER → d̂ (CT frame)│
                  (2,500 pts) └──────────────────┬──────────────────┘
                                                 ▼
 OUTPUTS  log σ̂, R̂, t̂, d̂ (2,500 → 8,192 by interpolation);  registered = R̂ (x + d̂) + t̂
```

Frames: A and B work between the camera and CT frames. C works only in the CT frame. The output line returns to
the camera frame.

---

## 4. Components

### 4.1 Inputs and cloud cleaning

As MODEL_IO §4. One addition, the order of cleaning, the same for synthetic and real clouds:

1. remove exact duplicate points (includes the `wrap` padding when a frame has fewer than 8,192 points);
2. statistical outlier removal (20 neighbours, 2.0 standard deviations), as MODEL_IO §4.2 step 3;
3. (bridge only, Section 4.4) FPS.

Note: `SimulationApp/simapp/io/compact_export.py` (`_sample_cloud_from_depth`) currently does neither step 1 nor
step 2. Either the loader does them at load time (preferred: one code path for synthetic and real) or the export
does them. Outlier removal matters because FPS picks stray points first and keeps them.

### 4.2 A. Scale head (design not final)

- Proposal: two small PointNet-style encoders (one for the cloud, one for the preop points), global max pooling,
  concatenation, an MLP → log σ̂. Last layer initialised to output 0 (σ̂ = 1).
- The cloud encoder gets **raw camera-frame coordinates, not centred**: σ acts about the lens, so the cloud's
  distance from the lens is the information σ rescales. Centring would remove it.
- Summary numbers concatenated into the MLP: the cloud's median depth, the cloud's range along its first principal
  axis, the preop liver's first-principal-axis range and bounding-box size.
- Baseline to report alongside: the same MLP on the summary numbers alone.
- Applied as MODEL_IO §7: `cloud_corrected = cloud / σ̂`, about the lens.
- Trained in stage 1 with the scale loss. A wrong σ leaves the silhouette unchanged, so only 3D losses supervise it.

### 4.3 B. Rigid matcher

- Self-P2IR's pose network (`models/lepard`): KPConv backbone (4 layers, first grid 1 mm, ball radius 2.5 mm,
  then 2/4/8 mm grids) → transformer with positional encoding → match matrix → weighted Procrustes → R̂, t̂.
- Unchanged except that it receives `cloud_corrected` instead of the cloud as given.
- KPConv's neighbourhoods are in mm (balls and grids), so the cloud's uneven density mostly affects how many points
  fall in a ball, not its size.

### 4.4 Bridge: from the rigid result to the decoder's cloud input

1. `q_j = R̂ᵀ (c'_j − t̂)`: cloud into the CT frame (origin = centre of the liver's dense surface samples).
2. Farthest-point sampling (FPS) to **N_c = 1,024** points.
   - Rule: each step picks the point farthest from its nearest already-picked point.
   - Anchor: the point closest to the CT origin (PIVOTS's rule; deterministic, same for training and test).
   - Purpose: even spacing. It removes the raster stripes (every 8th pixel on 960- or 1920-wide images is every 8th
     column) and the near-camera crowding. It does **not** equalise density with the preop side, which is
     impossible with the decoder's fixed pyramid and is not needed.
3. Minimum-count rule: FPS needs 1,024 distinct points. Training: drop samples with fewer, and log how many.
   Test: decided after counting how often real frames fall short.

Expected spacing after FPS (estimate, liver surface ≈ 750 cm²): synthetic ≈ 1.4 mm, real ≈ 3.1 mm; preop at 2,500
points ≈ 5.5 mm. The synthetic/real difference comes from the visible-area gap (Section 10, risk 1).

### 4.5 C. Deformation decoder (PIVOTS-style, trained from scratch)

Architecture as PIVOTS v5 (`PIVOTS/models/P_V2S_Net_V5_downsampled_intraop_v2_I2P_dgcnn.py`), sizes from its
released `params.yaml`, with the changes in the last table.

**Inputs**

| | Points | Per-point inputs |
|---|---|---|
| Preop | 2,500 surface points drawn from the 8,192 (random or FPS; already evenly spread) | xyz, outward normal |
| Cloud | 1,024 points from the bridge | xyz (normals optional, estimated) |

**Per-point features** (PIVOTS's preprocessor): xyz; sine/cosine position code at 8 frequencies
(2e-2 … 64); distance to the nearest point of the other set; input features. A shared 1×1 layer maps them to 50
numbers per point.

**Down (encoder)**: for both sets, the same weights. FPS + edge convolution over each point's k = 35 nearest
neighbours:

```
preop: 2500 → 239 → 144 → 92 → 35 → 8
cloud: 1024 → 239 → 144 → 92 → 35 → 8
```

**Up (decoder)**, coarsest level first. At each of the 6 levels (8, 35, 92, 144, 239, 2500 preop points):

1. upsample the preop features from the level below (attention over nearby coarse points; skipped at level 0);
2. I2P: each cloud point attends to its nearest preop points;
3. P2I: each preop point attends to its nearest cloud points;
4. a small head outputs d̂ at that level's preop points.

Neighbour searches use straight-line distance, so the coarse levels link visible and hidden parts of the liver.

**Released sizes kept**: features [200, 150, 110, 80, 60, 50], embedding 29, k = 35, 4 attention heads per
cross-attention, additive attention.

**Changes from PIVOTS**

| PIVOTS | Ours (v1) | Why |
|---|---|---|
| 30% interior points (inside test on a closed mesh) | surface points only | compact format holds surface only; no hole filling needed on P2I-LReg; interior points are a later test |
| distance-to-surface feature (0 on the surface) | dropped | always 0 without interior points |
| intraop 2,500 random points | 1,024 FPS points | even spacing, cheaper; still ≥ 239 for the pyramid |
| centred on the preop bounding box | CT origin (liver centre) | same purpose, already our convention |
| brute-force k-nearest-neighbour (full distance matrix) | keep at these sizes; swap for an efficient search if we go above ~2,500 | memory grows with the product of the two point counts |
| released weights | trained from scratch | different inputs; weights were trained with interior points |

**Code licence (decided)**: neither PIVOTS nor Self-P2IR ships a licence file.
- The decoder is **reimplemented** in `registration-coding/model/` (PyTorch 2, no VTK), with PIVOTS's code used only
  as a reference.
- Self-P2IR's rigid matcher (stage 1) is **run as an outside tool** in its own environment, not copied into our
  repository. The missing licence still applies to using it; whether that is acceptable for research use is for the user to
  confirm.

### 4.6 Output assembly

- Final d̂ is at 2,500 preop points. Interpolate to the 8,192 input points (MODEL_IO §7's output shape) and to the
  full mesh vertices for drawing: inverse-distance weights over the nearest k points (k = 4 to start).
- `registered = R̂ (x + d̂) + t̂`, camera frame, true size.

---

## 5. Losses

### Stage 1 (A + B), as `PLAN_SYNTH_TO_REAL.md` §6.2

| Loss | Definition | Weight |
|---|---|---|
| Scale | `|log σ̂ − log σ_true|` | 1.0 |
| Matching | focal loss on the match matrix against true correspondences (from `pixel_to_surface`) | 1.0 |
| Pose | mean ‖(R̂ x + t̂) − (R_true x + t_true)‖ | 1.0 |

### Stage 2 (C)

**Deformation, at every level** (PIVOTS's multi-level loss):

```
target at preop point i:   d*_i = R̂ᵀ (y_i − t̂) − x_i        y_i = true deformed position, camera frame
loss at level ℓ:           mean over that level's points of ‖d̂_i⁽ℓ⁾ − d*_i‖      (distance in mm, not squared)
total:                     5 × (finest level) + 1 × (each other level)      (PIVOTS's level weights)
```

**Units (all stage 2 terms).** Every 3D term is a mean Euclidean distance in **mm**: deformation, both Chamfers,
and the regularisers. No squared terms, no metres. With mixed units the terms differ by orders of magnitude (a
3–5 mm error is ~2.5e-5 as a squared distance in m², but ~3e-3 as a Chamfer in m), and a 0.1-weighted regulariser
would outweigh the deformation loss. With one unit and one form, the weights below mean what they say. (PIVOTS
itself used squared error in metres; we deliberately differ.)

- Because rotations keep distances, ‖R̂(x + d̂) + t̂ − y‖ = ‖d̂ − d*‖. So this equals the registered-point loss
  and d̂ also corrects whatever pose error is left.
- All points count, hidden ones included. This is the supervision our simulations add that published P2I-LReg
  methods lack.
- Reported (not only optimised): mean ‖·‖ in mm, split into visible and hidden points.

**Self-supervised terms** (work on real data too), `PLAN_SYNTH_TO_REAL.md` §6.2:

| Loss | Definition | Weight | v1? |
|---|---|---|---|
| Chamfer, one way | `cloud_corrected` → `registered` | 0.5 | yes |
| Visible Chamfer | visible model points ↔ `cloud_corrected` | 1.0 | yes |
| Silhouette | Dice + BCE between rendered `registered` and mask B | 1.0 | after a differentiable renderer is set up in the modern env |
| Regularisers | displacement size 0.1, neighbour smoothness 0.1, neighbour distances kept 0.3 (Vis2Reg) | | yes |

---

## 6. Training

| Stage | Trains | Inputs to C | Losses | Env |
|---|---|---|---|---|
| 1 | A + B | – | scale, matching, pose | Self-P2IR stack (PyTorch 1.10) |
| cache | – | run frozen A + B once over every sample; save σ̂, R̂, t̂ | – | Self-P2IR stack |
| 2 | C (A, B frozen) | q from the cached σ̂, R̂, t̂, **or** from true values plus noise | deformation (all levels) + self-supervised + regularisers | modern stack |
| 3 (optional) | all | – | all, low learning rate | needs one stack for everything |

- **Noise for "true values plus noise"**: rotation, translation and σ, all three. Starting guesses: 5°, 5 mm, 5%
  (σ multiplied by a log-normal factor, applied about the lens). Replace them with stage 1's measured validation
  errors once stage 1 exists.
- This lets stage 2 start **before** Self-P2IR's environment is ready: the decoder can be developed and tested on
  the first 200 samples with true poses plus noise.
- **Final stage 2** uses the cached predictions (or a mix with noisy true values).
- Optimiser: AdamW, one-cycle schedule, peak learning rate about 3e-4 (PIVOTS's tuned range: 1.9e-5 to 2.9e-4);
  batch size about 15, as PIVOTS. Starting values only.
- Augmentation: MODEL_IO §6 (preop-side rotation Q, ±1 mm noise, no scale augmentation).
- Splits by patient, from the compact index. Checkpoints chosen on synthetic validation only.
- Fixed seeds; 3 seeds for final runs.

---

## 7. Evaluation

| Where | Measures |
|---|---|
| Synthetic validation | scale error; RRE, RTE; 3D error of `registered` over the whole liver (mean, p95), split visible / hidden; shape-only error with the true pose; Dice of the rendered silhouette |
| P2I-LReg (zero-shot) | Dice and Chamfer distance, as Self-P2IR and Vis2Reg report them |

**Comparison rows**, on the same rigid output:

- rigid only (d̂ = 0);
- rigid + Self-P2IR's per-frame NDP;
- rigid + released PIVOTS v5 (`bench/pivots.py`);
- ours.

---

## 8. Checks before any long training

1. Losses are zero when the predictions equal the ground truth.
2. Frame check: with the true σ, R, t, the bridge's q lies on the true deformed surface (`x + d`) within the cloud
   noise.
3. FPS check: deterministic for the same input; no duplicates in the output; spacing even (nearest-neighbour
   distances within a narrow band).
4. Shapes and frames of every tensor match Section 3.
5. Overfit 16 samples to near-zero deformation loss.
6. One synthetic sample and one real P2I-LReg frame run end to end through A → B → C.
7. Parity with the reference: our decoder and PIVOTS's code, built with the same layer structure, loaded with
   identical random weights and run on the same input, give the same outputs (both run locally; needs approval).

---

## 9. Build order (each step needs approval before it starts)

1. **Data**: a pilot exists on gpu-a240 at `/data/khoalq/registration/data/synthetic/pilot100_compact/`: the 10
   cases × 1 deformation × 10 views = 100 samples, stages mixed between patients (7 × stage 1, 1 × stage 2,
   2 × stage 3). All 10 deformations ran the fixed 4 s (`stopped_at` = 4.0): the new stopping rule exists in
   `settle.py` / `solver.py`, but `presets.py`'s `_REPRODUCE` sets `stop_when_settled: False` for every batch
   preset. The data is valid (fixed 4 s is the reference the rule was measured against). Before the next batch:
   switch the rule on in `batch.py` for **both** the supine reference and the deformation runs, keeping the 4 s cap.
   Still to do: the loader with the cleaning order of Section 4.1.
2. **Decoder in the modern stack**, after the licence question is settled. Checks 1–5 of Section 8 using true poses.
3. **Decoder test on the pilot** with true poses plus noise: does the hidden-region error fall below "rigid
   only"? With about 10 patients this is a sanity and overfitting test, not a test of generalisation: split by
   patient (e.g. 8 train / 2 held out) and read the held-out numbers as rough.
4. **Self-P2IR environment** under `/data/khoalq`; released-weights check on P2I-LReg (Dice ≈ 79).
5. **Stage 1**: scale head + adapter, rigid training; cache σ̂, R̂, t̂.
6. **Stage 2** on cached predictions; evaluation on P2I-LReg; comparison rows.
7. **The remaining 40 cases**, then the larger batch if the results justify it.

---

## 10. Risks and open questions

1. **Visible-area gap** (synthetic 2.8% vs real 13%). The decoder would train on patches about a fifth the size of
   the test ones, with neighbourhoods half as wide in mm. Fix in the data (camera distances, after the PCA rule)
   before the main training run.
2. **Trust in hidden-region supervision.** The simulated hidden deformation depends on our boundary conditions and
   materials. Report visible and hidden errors separately on synthetic data; on real data only visible measures
   exist.
3. **σ error** is not rigid (it moves points along the camera rays). Included in the stage 2 noise.
4. **Point counts** 2,500 / 1,024 are starting values. Higher counts need an efficient neighbour search.
5. **Interior points**: later test, using the simulation's FEM nodes (exact displacements), saved once per case and
   deformation.
6. **Scale head design** is not final.
7. **Renderer in the modern stack** for the silhouette loss (PyTorch3D or an alternative).
8. **Minimum-count rule** at test time.

Decisions taken (2026-12-09):

- N_c = 1,024 cloud points and 2,500 preop points as starting values: **yes**.
- Stage 2 developed on true poses plus noise first (build order step 3), before Self-P2IR is set up: **yes**.
- Silhouette loss: **later**; v1 uses the 3D terms only (multi-level deformation, Chamfers, regularisers).
- Code: **reimplement the decoder**; run Self-P2IR's stage 1 as an outside tool (Section 4.5).

---

## 11. Changes to existing documents, once this plan is accepted

| Document | Change |
|---|---|
| `PLAN_SYNTH_TO_REAL.md` §6.1 | point to this plan for the deformation design |
| `PLAN_SYNTH_TO_REAL.md` §6.2 | deformation loss at every decoder level (weights 5 / 1) |
| `PLAN_SYNTH_TO_REAL.md` §7 | stage 2 may start on true poses plus noise |
| `MODEL_IO.md` §4.2 | state that duplicate and outlier removal happen at load time for both synthetic and real clouds |
| `MODEL_IO.md` §7 | note that d̂ is predicted at 2,500 points and interpolated to the 8,192 output points |
