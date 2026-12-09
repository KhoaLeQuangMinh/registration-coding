# Model interface (frozen 2026-12-07)

What one sample gives the model, what the model returns, and the answers stored for training. The generator
export, the data loader, the losses and the evaluation are all written against this file. Changing it means
changing all of them, so change it on purpose and date the change at the bottom.

Context: [PLAN_SYNTH_TO_REAL.md](PLAN_SYNTH_TO_REAL.md), Phase 1. The model is built on Self-P2IR (option A) with
an added depth-scale head and a learned deformation network. It is trained on synthetic data only and tested
zero-shot on P2I-LReg.

---

## 1. Frames and units

All lengths are in **metres**.

**CT frame.** The preoperative liver's frame.
- Axes are the CT's patient axes (SimulationApp: x toward the patient's right, y front, z head).
- The origin is the centroid of the undeformed liver surface (the mean of the dense surface samples, Section 4.1).
- The offset from the CT's own coordinates is stored per case, so results can be mapped back.
- P2I-LReg's meshes (`reconstructed_mesh_world_m.obj`) are centred the same way at test time. The metrics don't
  depend on this choice.

**Camera frame.** OpenCV convention: x right in the image, y down, z forward; the lens at (0, 0, 0).
- Everything about a view (the cloud, the pose, the registered liver) is in this frame.
- Self-P2IR's code works in Blender's camera frame (y up, looking along −z). Where we reuse it, the loader
  converts with `ocv2blender = diag(1, −1, −1)`, applied to points as `p_bld = ocv2blender · p_ocv`. A test checks
  that the round trip is the identity and that no mirror is introduced.

**Pixels.** u to the right and v down, from the top-left corner. H × W is the image size of the sample.

---

## 2. Symbols

| Symbol | Meaning |
|---|---|
| x_i | a point on the undeformed CT liver surface, CT frame |
| y_i | the same material point after the simulated deformation, CT frame (Section 3) |
| R, t | pose: `p_cam = R · p_ct + t` |
| d_i | displacement of point i, CT frame, after the whole-liver motion is removed (Section 3) |
| σ | depth scale of the input cloud: the cloud is σ times too far from the lens (Section 5) |
| K | calibrated intrinsics (fx, fy, cx, cy) |
| K_c | K with the principal point replaced by the image centre (W/2, H/2); what clouds are back-projected with |

---

## 3. Pose versus deformation (decided: the whole-liver motion goes into the pose)

The simulation moves the liver as a whole (gravity, gas) as well as changing its shape. The split is made
unambiguous like this:

1. **Simulated positions.** `y_i = x_i + (x_i,surgery − x_i,supine)` (supine subtraction, as in the batch).
2. **Best-fit rigid motion.** (R_d, t_d) minimises Σ ‖R_d x_i + t_d − y_i‖² over the dense surface samples
   (Kabsch). The samples are uniform on the surface, so this weights the surface by area.
3. **Shape change only.** `z_i = R_dᵀ (y_i − t_d)`, the deformed shape put back where the undeformed liver was.
4. **Target displacement.** `d_i = z_i − x_i`.
5. **Target pose.** If the view's world → camera transform is (R_w, t_w):
   `R_true = R_w R_d` and `t_true = R_w t_d + t_w`.

Then, exactly:

```
true deformed liver in the camera frame  =  R_true · (x_i + d_i) + t_true
```

which is also how the model's outputs are combined (Section 7). The displacement is in the **CT frame** and is
applied **before** the pose, as in Self-P2IR. So all views of one deformation share the same d_i, and only R, t
differ between views.

(R_d, t_d), z_i and d_i belong to the deformation, not the view. They are computed once per deformation and
stored with it.

---

## 4. Inputs

### 4.1 Preoperative liver

| Name | Shape | How it is made (as Self-P2IR's `datasets/dataset.py`) |
|---|---|---|
| `preop_points` | (8192, 3) | dense samples: 200,000 uniform on the CT liver mesh, thinned by a 0.6 mm voxel grid; each load draws 8192 at random |
| `preop_normals` | (8192, 3) | outward normal of the nearest mesh vertex |
| `preop_faces` | (F, 3) | triangles of the CT liver mesh, for drawing silhouettes |

Each dense sample also stores its **triangle id and barycentric weights** on the full-resolution mesh, so its
deformed position, visibility and correspondences can be read exactly from the per-deformation and per-view
files.

### 4.2 Intraoperative cloud (liver only; decided)

The real P2I-LReg `.ply` holds one point per pixel. The background pixels all share one point, which is the lens
(depth 0). Self-P2IR's loader removes duplicates and outliers, so its network sees **the liver points only**. Ours
is built the same way.

Building it from a depth map D (H × W) and a liver mask B:

1. **Back-project with the image centre.** `T = K_c⁻¹ (D ⊙ B)`: liver pixels give their 3D point, and every other
   pixel gives (0, 0, 0), the lens.
2. **PCA scale.** Take all H·W points of T, including the ones at the lens. Find their first principal axis and
   the range (max − min) along it, `r_cloud`. With `r_CT` the same range for the CT liver's dense samples,
   `σ_pca = r_CT / r_cloud` and `T ← σ_pca · T`, about the lens. (Reproduced on 84 real frames within 0.5%; plan
   §2.3.)
3. **Liver points only, as Self-P2IR's loader does.** Take every 8th pixel in raster order. Remove duplicates.
   Apply statistical outlier removal (20 neighbours, 2.0 standard deviations). Drop points at (0, 0, 0).
4. **Fixed size.** Draw 8192 points at random without replacement, or, if there are fewer, pad by repeating
   (`np.pad(..., 'wrap')`).

| Name | Shape | Content |
|---|---|---|
| `cloud` | (8192, 3) | the result: camera frame, PCA-scaled, liver only |
| `mask` | (H, W) | the liver mask B used above (the noisy, segmentation-like one) |
| `K` | (3, 3) | calibrated intrinsics, used to draw silhouettes |
| `image_size` | (2,) | H, W |

Synthetic: D is the noisy monocular-style depth (the `monocular` profile) and B the noisy mask.

Real (P2I-LReg): the `.ply` is already PCA-scaled and in mm, and it is shifted (the lens point sits 93–128 mm
from the file's origin). The loader must:
1. convert to metres;
2. subtract the lens point (the shared background point) so the lens is at the origin;
3. run steps 3–4.
`K` is `real/CAM_K.yml`; the mask is `real/labels/<frame>/label.png`.

---

## 5. The depth scale σ

σ is defined **about the lens**, per pixel along its own ray:

```
σ_true = median over liver pixels j of  z_cloud,j / z_true,j
```

- z_cloud,j is the depth of pixel j in the cloud after step 2.
- z_true,j is the true depth of the liver surface at that pixel (from the clean z-buffer).
- The median absorbs the monocular-style warps.
- σ > 1 means the cloud is too big and too far away.

A wrong σ leaves the silhouette unchanged (σ cancels in projection), so only 3D losses can supervise it.

---

## 6. Augmentation (decided: no scale augmentation)

Applied at load time to synthetic training samples only:

- **Rotation of the preop side only.** Q from Euler angles (z, y, x), each drawn N(0, 0.06 rad) and clipped to
  ±0.18 rad (Self-P2IR's values). Apply to `preop_points` and `preop_normals` (and to the faces' vertices when
  drawing). Update the answers: `R_true ← R_true Qᵀ`, `d_i ← Q d_i`; t_true is unchanged because Q turns about the
  CT origin. Self-P2IR sometimes rotates the cloud side instead; we don't, because that would break the cloud's
  match with the mask and K that the silhouette loss relies on.
- **Noise.** Uniform ±1 mm per coordinate on `preop_points` and `cloud` (Self-P2IR: `augment_noise = 0.002`). The
  answers stay on the clean points.
- **No scale augmentation.** Self-P2IR's 0.8–1.25 scaling is dropped: the PCA rule already produces realistic
  scale errors, and σ is a separate output.

---

## 7. Outputs

| Name | Shape | Content |
|---|---|---|
| `log_sigma` | (1,) | predicted log σ |
| `R` | (3, 3) | rotation, CT → camera; a proper rotation (det +1) |
| `t` | (3,) | translation, CT → camera, metres, true size |
| `displacement` | (8192, 3) | d̂_i per input preop point, CT frame |

Derived:

```
registered       = R · (preop_points + displacement) + t     the deformed liver, camera frame, true size
cloud_corrected  = cloud / σ̂                                  the cloud at its estimated true size
```

For drawing the silhouette, the full mesh is deformed by interpolating d̂ from the sample points to the vertices
(nearest samples, inverse-distance weights), then posed with R, t and projected with K.

Self-P2IR's rigid network works on the cloud as given. Ours first divides the cloud by σ̂ about the lens, then runs
the matcher on `cloud_corrected`.

---

## 8. Stored answers (synthetic only)

| Name | Shape | Stored | Used for |
|---|---|---|---|
| `sigma_true` | (1,) | per view | scale loss; scale error |
| `sigma_pca` | (1,) | per view | reference: the factor the rule applied |
| `R_true`, `t_true` | (3, 3), (3,) | per view | pose loss; RRE, RTE |
| `R_d`, `t_d` | (3, 3), (3,) | per deformation | builds R_true, t_true |
| `z` (shape-only positions) | per dense sample, or per full-mesh vertex | per deformation | d_i = z_i − x_i; deformation loss; 3D error over the whole liver |
| `visible` | per dense sample | per view | visible-only losses and metrics. A point counts as visible if it is inside the image field, on a liver pixel of the clean mask, and within 2 mm of the z-buffer depth there |
| `pixel_to_surface` | liver pixels: triangle id + barycentric | per view | exact correspondences: the preop position (undeformed mesh, same triangle and weights) of every cloud point |
| `depth_true`, `mask_clean` | (H, W) | per view | σ_true; checks; noise analysis |
| `depth_noisy` | (H, W) | per view | rebuilds the cloud (Section 4.2) |
| `K`, image size, round field | | per view | |
| metadata | | per view / deformation | case, split, stage, tilt, gas volume, E, ν, ligament scale, port, scope angle, fov, liver share of the image, visible share of the liver, seeds |

The storage format (compact `.npz` files plus `index.parquet`) is Phase 2's job (plan §2.6). It must keep the
fields above and the full noisy depth map, so that a different cloud recipe can be rebuilt without re-simulating.

---

## 9. Checks the export and loader must pass

1. **Silhouette.** Projecting `R_true (x + d) + t_true` with K reproduces `mask_clean`: Dice ≥ 0.99 on liver pixels
   not hidden by other organs.
2. **Depth.** For visible points, the projected depth matches `depth_true` within 1 mm.
3. **Scale.** On the clean depth with no warp, `σ_true = σ_pca` to 1e-6.
4. **Projection invariance.** Scaling the cloud by any σ about the lens leaves its projection with K_c unchanged.
5. **Correspondences.** `pixel_to_surface` mapped through the deformation and the pose lands within 1 mm of the
   clean back-projected pixel.
6. **Rigid split.** The Kabsch residual is minimal: re-running the best fit on z_i gives the identity, and the
   mean of d_i is about 0.
7. **Augmentation.** After a random Q, the combination in Section 3 still reproduces the deformed liver exactly.
8. **Frames.** `ocv2blender` round trip is the identity; a known asymmetric shape keeps its handedness.
9. **Real loader.** On P2I-LReg, the recovered lens point reprojects the liver points onto their own pixels with
   K_c (median error < 1 px).

---

## Changes

- 2026-12-07: first version. Decisions: liver-only cloud; displacement in the CT frame, applied before the pose;
  the whole-liver motion of the deformation goes into the pose; no scale augmentation.
