"""Stage 2 deformation losses and diagnostic metrics (MODEL_PLAN.md §5).

Every 3D loss term is a mean Euclidean distance in **mm** (no squared distances, no metres), so the weights
(5/1 multi-level, 0.5 one-way Chamfer, 1.0 visible Chamfer, 0.1 disp mag, 0.1 smoothness, 0.3 edge preservation)
have consistent physical scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from model.nets.pivots_decoder import gather_neighbors, gather_points, knn_indices

M_TO_MM = 1000.0
EPS = 1e-16


def _safe_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Smooth Euclidean norm avoiding NaN gradient at exact zero."""
    return torch.sqrt((x * x).sum(dim=dim) + EPS)


@dataclass(frozen=True)
class Stage2LossWeights:
    deform_finest: float = 5.0
    deform_coarse: float = 1.0
    chamfer_oneway: float = 0.5
    chamfer_visible: float = 1.0
    reg_disp_mag: float = 0.1
    reg_smooth: float = 0.1
    reg_edge: float = 0.3
    reg_k: int = 8


class Stage2DeformLoss(nn.Module):
    """Multi-level supervised + self-supervised 3D deformation loss in mm (MODEL_PLAN.md §5)."""

    def __init__(self, weights: Stage2LossWeights = Stage2LossWeights()):
        super().__init__()
        self.w = weights

    def forward(
        self,
        out: dict[str, object],
        preop_xyz_clean: torch.Tensor,
        cloud_ct: torch.Tensor,
        d_target: torch.Tensor,
        visible: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and per-term breakdown + visible/hidden mm diagnostics.

        All coordinates and displacements are in CT frame, metres; all reported losses/errors are in mm.
        """
        level_preds: list[dict[str, torch.Tensor]] = out["level_preds"]  # type: ignore[assignment]
        pred_disp: torch.Tensor = out["pred_disp"]                       # type: ignore[assignment]

        # 1. Multi-level supervised deformation loss (mm): 5x finest + 1x each coarse level
        deform_coarse = torch.tensor(0.0, device=pred_disp.device)
        for lp in level_preds[:-1]:
            tgt_l = gather_points(d_target, lp["idx"])
            deform_coarse = deform_coarse + _safe_norm(lp["disp"] - tgt_l).mean() * M_TO_MM
        deform_finest = _safe_norm(pred_disp - d_target).mean() * M_TO_MM
        loss_deform = self.w.deform_finest * deform_finest + self.w.deform_coarse * deform_coarse

        # 2. One-way Chamfer (cloud_ct -> deformed preop in CT frame, identical to camera frame by rotation invariance)
        deformed_ct = preop_xyz_clean + pred_disp                      # (B, N_p, 3)
        d_mat = torch.cdist(cloud_ct, deformed_ct, compute_mode="donot_use_mm_for_euclid_dist")
        loss_cd_oneway = d_mat.min(dim=2).values.mean() * M_TO_MM

        # 3. Visible-domain symmetric Chamfer (visible model points <-> cloud_ct), per batch item
        vis_terms = []
        for b_i in range(pred_disp.shape[0]):
            vmask = visible[b_i]
            if vmask.any():
                d_vis = torch.cdist(deformed_ct[b_i, vmask], cloud_ct[b_i],
                                    compute_mode="donot_use_mm_for_euclid_dist")
                c2m = d_vis.min(dim=0).values.mean()
                m2c = d_vis.min(dim=1).values.mean()
                vis_terms.append(0.5 * (c2m + m2c) * M_TO_MM)
        if vis_terms:
            loss_cd_vis = torch.stack(vis_terms).mean()
        else:
            loss_cd_vis = torch.tensor(0.0, device=pred_disp.device)

        # 4. Vis2Reg regularisers (all in mm)
        loss_reg_mag = _safe_norm(pred_disp).mean() * M_TO_MM
        # k-NN smoothness & edge-length preservation on preop surface (exclude self = col 0)
        k_nb = min(self.w.reg_k + 1, preop_xyz_clean.shape[1])
        nb_idx = knn_indices(preop_xyz_clean, preop_xyz_clean, k=k_nb)[:, :, 1:]  # (B, N_p, k)
        nb_disp = gather_neighbors(pred_disp, nb_idx)                  # (B, N_p, k, 3)
        loss_reg_smooth = _safe_norm(pred_disp.unsqueeze(2) - nb_disp).mean() * M_TO_MM

        nb_x0 = gather_neighbors(preop_xyz_clean, nb_idx)
        nb_x1 = gather_neighbors(deformed_ct, nb_idx)
        len0 = _safe_norm(preop_xyz_clean.unsqueeze(2) - nb_x0)
        len1 = _safe_norm(deformed_ct.unsqueeze(2) - nb_x1)
        loss_reg_edge = torch.abs(len1 - len0).mean() * M_TO_MM

        total = (
            loss_deform
            + self.w.chamfer_oneway * loss_cd_oneway
            + self.w.chamfer_visible * loss_cd_vis
            + self.w.reg_disp_mag * loss_reg_mag
            + self.w.reg_smooth * loss_reg_smooth
            + self.w.reg_edge * loss_reg_edge
        )

        # 5. Diagnostic metrics (detached, in mm)
        with torch.no_grad():
            err_pt = _safe_norm(pred_disp - d_target) * M_TO_MM        # (B, N_p)
            rigid_pt = _safe_norm(d_target) * M_TO_MM                  # (B, N_p) error when d_hat = 0
            vis_f = visible.float()
            hid_f = (~visible).float()
            err_vis = (err_pt * vis_f).sum() / vis_f.sum().clamp_min(1.0)
            err_hid = (err_pt * hid_f).sum() / hid_f.sum().clamp_min(1.0)
            rigid_vis = (rigid_pt * vis_f).sum() / vis_f.sum().clamp_min(1.0)
            rigid_hid = (rigid_pt * hid_f).sum() / hid_f.sum().clamp_min(1.0)

        return {
            "total": total,
            "deform_finest_mm": deform_finest,
            "deform_coarse_mm": deform_coarse,
            "cd_oneway_mm": loss_cd_oneway,
            "cd_vis_mm": loss_cd_vis,
            "reg_mag_mm": loss_reg_mag,
            "reg_smooth_mm": loss_reg_smooth,
            "reg_edge_mm": loss_reg_edge,
            "err_all_mm": err_pt.mean(),
            "err_p95_mm": torch.quantile(err_pt.reshape(-1), 0.95),
            "err_vis_mm": err_vis,
            "err_hid_mm": err_hid,
            "rigid_all_mm": rigid_pt.mean(),
            "rigid_vis_mm": rigid_vis,
            "rigid_hid_mm": rigid_hid,
        }
