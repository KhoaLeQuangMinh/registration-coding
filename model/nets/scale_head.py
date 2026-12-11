"""Stage 1 depth-scale head (MODEL_PLAN.md §4.2).

Predicts log(sigma_hat) from:
  - raw, un-centered camera-frame intraop cloud (preserving distance from lens (0, 0, 0)),
  - CT-frame preoperative liver surface,
  - explicit geometric summary scalars (cloud median depth, cloud p10/p90 depth, cloud 1st-PC range,
    preop 1st-PC range, preop bounding-box diagonal).

Also supports `scalars_only=True` as the lightweight baseline specified in MODEL_PLAN.md §4.2.
Last linear layer is zero-initialized so sigma_hat = 1.0 at initialization.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _pc1_range_torch(xyz: torch.Tensor) -> torch.Tensor:
    """Differentiable-safe 1st-principal-axis range (max - min) per batch element: (B, N, 3) -> (B, 1)."""
    centered = xyz - xyz.mean(dim=1, keepdim=True)
    cov = torch.bmm(centered.transpose(1, 2), centered)                # (B, 3, 3)
    _, eigvecs = torch.linalg.eigh(cov)                                # ascending eigenvalues
    axis = eigvecs[:, :, -1:]                                          # (B, 3, 1)
    proj = torch.bmm(centered, axis).squeeze(-1)                       # (B, N)
    return (proj.max(dim=1).values - proj.min(dim=1).values).unsqueeze(-1)


def compute_scale_scalars(
    cloud_cam: torch.Tensor,
    preop_xyz: torch.Tensor,
    fx_over_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 7 explicit geometric summary scalars (B, 7): depths/spans in m + lens zoom fx/W."""
    z = cloud_cam[:, :, 2]                                             # (B, N_c)
    med_z = torch.median(z, dim=1).values.unsqueeze(-1)
    p10_z = torch.quantile(z, 0.10, dim=1).unsqueeze(-1)
    p90_z = torch.quantile(z, 0.90, dim=1).unsqueeze(-1)
    cloud_pc1 = _pc1_range_torch(cloud_cam)
    preop_pc1 = _pc1_range_torch(preop_xyz)
    preop_span = preop_xyz.max(dim=1).values - preop_xyz.min(dim=1).values
    preop_diag = torch.linalg.norm(preop_span, dim=-1, keepdim=True)
    if fx_over_w is None:
        fxw = torch.full_like(med_z, 0.80)
    else:
        fxw = fx_over_w.to(device=med_z.device, dtype=med_z.dtype).view(-1, 1)
    return torch.cat([med_z, p10_z, p90_z, cloud_pc1, preop_pc1, preop_diag, fxw], dim=-1)


class _PointNetEncoder(nn.Module):
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.net(xyz).max(dim=1).values                         # (B, out_dim)


class ScaleHead(nn.Module):
    """Predicts log_sigma (B, 1) and applies cloud_corrected = cloud_cam / exp(log_sigma)."""

    def __init__(self, feat_dim: int = 256, hidden_dim: int = 128, scalars_only: bool = False):
        super().__init__()
        self.scalars_only = bool(scalars_only)
        n_scalars = 7
        if not self.scalars_only:
            self.cloud_enc = _PointNetEncoder(feat_dim)
            self.preop_enc = _PointNetEncoder(feat_dim)
            in_dim = 2 * feat_dim + n_scalars
        else:
            in_dim = n_scalars

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Zero-init final layer -> log_sigma = 0 -> sigma_hat = 1.0 at start
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        cloud_cam: torch.Tensor,
        preop_xyz: torch.Tensor,
        fx_over_w: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        scalars = compute_scale_scalars(cloud_cam, preop_xyz, fx_over_w=fx_over_w)
        if self.scalars_only:
            feat = scalars
        else:
            feat = torch.cat([self.cloud_enc(cloud_cam), self.preop_enc(preop_xyz), scalars], dim=-1)
        log_sigma = self.mlp(feat)                                     # (B, 1)
        sigma = torch.exp(log_sigma.clamp(-2.0, 2.0))                  # safe numerical bounds
        cloud_corrected = cloud_cam / sigma.unsqueeze(-1)
        return {"log_sigma": log_sigma, "sigma": sigma, "cloud_corrected": cloud_corrected}
