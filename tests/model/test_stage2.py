"""Unit tests verifying MODEL_PLAN.md §8 checks (#1–#4, plus ScaleHead and gradient flow)."""
from __future__ import annotations

import numpy as np
import torch

from model.data.cleaning import (
    clean_cloud,
    farthest_point_sample_np,
    farthest_point_sample_torch,
    interpolate_idw,
)
from model.losses.deform_losses import Stage2DeformLoss, Stage2LossWeights
from model.nets.pivots_decoder import PivotsSurfaceDecoder, gather_points
from model.nets.scale_head import ScaleHead


def _sphere_points(n: int, radius: float = 0.08, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts * radius, pts


def test_cleaning_and_fps_deterministic_no_dups_even_spacing():
    # Build a synthetic dense patch with wrap duplicates + 20 gross outliers
    rng = np.random.default_rng(0)
    u = rng.uniform(-0.04, 0.04, 2000)
    v = rng.uniform(-0.04, 0.04, 2000)
    patch = np.stack([u, v, np.full_like(u, 0.12) + 0.002 * np.sin(30 * u)], axis=1)
    dups = patch[:500]
    outliers = rng.uniform(-0.5, 0.5, (20, 3)) + np.array([0.0, 0.0, 0.4])
    raw = np.vstack([patch, dups, outliers, np.zeros((10, 3))])

    cleaned = clean_cloud(raw, k=20, std_ratio=2.0)
    # No zeros, no duplicates, gross outliers removed
    assert not np.any(np.all(cleaned == 0.0, axis=1))
    assert len(cleaned) <= len(patch) + 5
    assert cleaned[:, 2].max() < 0.20

    # Deterministic FPS anchored at origin
    idx1, p1 = farthest_point_sample_np(cleaned, 512, anchor_origin=True)
    idx2, p2 = farthest_point_sample_np(cleaned, 512, anchor_origin=True)
    assert np.array_equal(idx1, idx2)
    assert len(np.unique(idx1)) == 512
    assert np.allclose(p1, p2)

    # Even spacing check: nearest-neighbour distances have tight spread (CV < 0.35)
    from scipy.spatial import cKDTree
    dists, _ = cKDTree(p1).query(p1, k=2)
    nn = dists[:, 1]
    assert nn.std() / nn.mean() < 0.35

    # Torch batched FPS matches numpy FPS deterministically
    t_pts = torch.from_numpy(cleaned.astype(np.float32)).unsqueeze(0)
    t_idx = farthest_point_sample_torch(t_pts, 128, anchor_origin=True)[0].numpy()
    n_idx, _ = farthest_point_sample_np(cleaned, 128, anchor_origin=True)
    assert np.array_equal(t_idx, n_idx)


def test_losses_zero_at_ground_truth():
    """MODEL_PLAN.md §8 #1: supervised + Chamfer losses are ~0 when prediction equals ground truth."""
    pts, _ = _sphere_points(500, radius=0.08, seed=1)
    x = torch.from_numpy(pts.astype(np.float32)).unsqueeze(0)
    # Rigid-free bend
    d_true = torch.zeros_like(x)
    d_true[:, :, 1] = 0.006 * torch.sin(20.0 * x[:, :, 0])
    visible = (x[:, :, 2] > 0.02)
    y_vis = (x + d_true)[0, visible[0]].unsqueeze(0)

    # Build exact multi-level ground-truth predictions
    idx_full = torch.arange(500).unsqueeze(0)
    level_preds = [{"disp": gather_points(d_true, idx_full[:, :m]), "idx": idx_full[:, :m]}
                   for m in (8, 35, 92, 144, 239, 500)]
    out = {"pred_disp": d_true, "level_preds": level_preds}

    # With regularisers off, supervised + both Chamfers must be ~0
    crit = Stage2DeformLoss(Stage2LossWeights(
        deform_finest=5.0, deform_coarse=1.0, chamfer_oneway=0.5, chamfer_visible=1.0,
        reg_disp_mag=0.0, reg_smooth=0.0, reg_edge=0.0,
    ))
    losses = crit(out, x, y_vis, d_true, visible)
    assert losses["deform_finest_mm"].item() < 1e-3
    assert losses["deform_coarse_mm"].item() < 1e-3
    assert losses["cd_oneway_mm"].item() < 1e-3
    assert losses["cd_vis_mm"].item() < 1e-3
    assert losses["total"].item() < 1e-2


def test_decoder_shapes_zero_init_idw_and_gradients():
    """MODEL_PLAN.md §8 #4: exact shapes, zero-init, 2500->8192 IDW interpolation, finite gradients."""
    torch.manual_seed(0)
    model = PivotsSurfaceDecoder(pyramid_points=(8, 16, 32, 64, 128), k_neighbors=16)
    b, n_p, n_c = 2, 256, 192
    pts, norms = _sphere_points(n_p, radius=0.08, seed=2)
    preop_xyz = torch.from_numpy(pts.astype(np.float32)).unsqueeze(0).repeat(b, 1, 1)
    preop_normals = torch.from_numpy(norms.astype(np.float32)).unsqueeze(0).repeat(b, 1, 1)
    cloud_ct = preop_xyz[:, :n_c, :] + 0.003

    out = model(preop_xyz, preop_normals, cloud_ct)
    assert out["pred_disp"].shape == (b, n_p, 3)
    assert len(out["level_preds"]) == 6
    # Zero-initialized heads start at exactly 0 displacement
    assert torch.allclose(out["pred_disp"], torch.zeros_like(out["pred_disp"]), atol=1e-7)

    # IDW interpolation to 8,192 points (MODEL_PLAN.md §4.6)
    tgt_pts, _ = _sphere_points(8192, radius=0.08, seed=3)
    tgt_xyz = torch.from_numpy(tgt_pts.astype(np.float32)).unsqueeze(0).repeat(b, 1, 1)
    d_8192 = PivotsSurfaceDecoder.interpolate_to_points(preop_xyz, out["pred_disp"], tgt_xyz, k=4)
    assert d_8192.shape == (b, 8192, 3)

    # Constant field interpolation is exact
    const_disp = torch.full((b, n_p, 3), 0.007)
    assert torch.allclose(interpolate_idw(preop_xyz, const_disp, tgt_xyz, k=4),
                          torch.full((b, 8192, 3), 0.007), atol=1e-6)

    # Full backward pass has finite non-zero gradients
    d_target = torch.full((b, n_p, 3), 0.005)
    visible = torch.zeros((b, n_p), dtype=torch.bool)
    visible[:, :64] = True
    losses = Stage2DeformLoss()(out, preop_xyz, cloud_ct, d_target, visible)
    losses["total"].backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_scale_head_zero_init_and_scalars_baseline():
    torch.manual_seed(0)
    b, n_c, n_p = 2, 128, 256
    cloud_cam = torch.randn(b, n_c, 3) * 0.03 + torch.tensor([0.0, 0.0, 0.14])
    preop_xyz = torch.randn(b, n_p, 3) * 0.06
    for scalars_only in (False, True):
        head = ScaleHead(scalars_only=scalars_only)
        res = head(cloud_cam, preop_xyz)
        assert res["log_sigma"].shape == (b, 1)
        assert torch.allclose(res["sigma"], torch.ones(b, 1), atol=1e-6)
        assert torch.allclose(res["cloud_corrected"], cloud_cam, atol=1e-6)
        loss = (res["log_sigma"] - 0.4).abs().mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
