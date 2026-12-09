"""Shared cloud cleaning, deterministic FPS, and k-NN inverse-distance interpolation (MODEL_PLAN.md §4.1, §4.4, §4.6).

Used identically for synthetic and real P2I-LReg clouds so train and test share one code path:
  1. Remove exact duplicate points (strips wrap padding when a frame has < 8,192 points).
  2. Statistical outlier removal (k = 20 neighbours, 2.0 std dev; MODEL_IO.md §4.2).
  3. Deterministic farthest-point sampling (anchored at the point closest to the CT origin) to N_c = 1,024.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


def remove_duplicates(points: np.ndarray, decimals: int = 6) -> np.ndarray:
    """Drop exact (or sub-micrometre) duplicate points while preserving deterministic order."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= 1:
        return pts
    rounded = np.round(pts, decimals=decimals)
    _, keep = np.unique(rounded, axis=0, return_index=True)
    keep.sort()
    return pts[keep]


def statistical_outlier_removal(points: np.ndarray, k: int = 20, std_ratio: float = 2.0) -> np.ndarray:
    """Remove points whose mean distance to their k nearest neighbours exceeds mean + std_ratio * std."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= k + 1:
        return pts
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=k + 1)          # column 0 is self (distance 0)
    mean_d = dists[:, 1:].mean(axis=1)
    thresh = float(mean_d.mean() + std_ratio * mean_d.std())
    keep = mean_d <= thresh
    return pts[keep] if keep.any() else pts


def clean_cloud(points: np.ndarray, k: int = 20, std_ratio: float = 2.0) -> np.ndarray:
    """Drop zero/non-finite points, remove duplicates, then apply statistical outlier removal."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return pts.reshape(0, 3)
    valid = np.isfinite(pts).all(axis=1) & ~np.all(pts == 0.0, axis=1)
    pts = pts[valid]
    pts = remove_duplicates(pts)
    pts = statistical_outlier_removal(pts, k=k, std_ratio=std_ratio)
    return pts


def farthest_point_sample_np(points: np.ndarray, n_samples: int, anchor_origin: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic FPS in numpy (returns indices, sampled_points).

    Anchor rule (MODEL_PLAN.md §4.4): start from the point closest to the CT origin (0, 0, 0).
    If `len(points) < n_samples`, wraps indices after taking all unique points.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.zeros(n_samples, dtype=np.int64), np.zeros((n_samples, 3), dtype=np.float64)
    if n <= n_samples:
        idx = np.arange(n, dtype=np.int64)
        if n < n_samples:
            idx = np.pad(idx, (0, n_samples - n), mode="wrap")
        return idx, pts[idx]

    selected = np.empty(n_samples, dtype=np.int64)
    if anchor_origin:
        first = int(np.argmin(np.sum(pts ** 2, axis=1)))
    else:
        first = 0
    selected[0] = first
    diff = pts - pts[first]
    min_d2 = np.einsum("ij,ij->i", diff, diff)
    for i in range(1, n_samples):
        nxt = int(np.argmax(min_d2))
        selected[i] = nxt
        diff = pts - pts[nxt]
        d2 = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_d2, d2, out=min_d2)
    return selected, pts[selected]


@torch.no_grad()
def farthest_point_sample_torch(xyz: torch.Tensor, n_samples: int, anchor_origin: bool = True) -> torch.Tensor:
    """Batched deterministic FPS on CPU or GPU.

    Args:
        xyz: (B, N, 3) point coordinates.
        n_samples: number of points to sample (<= N).
    Returns:
        idx: (B, n_samples) long tensor of indices.
    """
    b, n, _ = xyz.shape
    device = xyz.device
    if n_samples >= n:
        return torch.arange(n, device=device).unsqueeze(0).expand(b, n)[:, :n_samples].contiguous()

    idx = torch.empty((b, n_samples), dtype=torch.long, device=device)
    if anchor_origin:
        farthest = torch.argmin((xyz ** 2).sum(dim=-1), dim=1)
    else:
        farthest = torch.zeros(b, dtype=torch.long, device=device)

    batch_idx = torch.arange(b, dtype=torch.long, device=device)
    distances = torch.full((b, n), float("inf"), device=device, dtype=xyz.dtype)
    for i in range(n_samples):
        idx[:, i] = farthest
        centroid = xyz[batch_idx, farthest].unsqueeze(1)          # (B, 1, 3)
        dist2 = ((xyz - centroid) ** 2).sum(dim=-1)               # (B, N)
        distances = torch.minimum(distances, dist2)
        farthest = torch.argmax(distances, dim=1)
    return idx


def interpolate_idw(src_xyz: torch.Tensor, src_vals: torch.Tensor, tgt_xyz: torch.Tensor,
                    k: int = 4, eps: float = 1e-8) -> torch.Tensor:
    """Inverse-distance-weighted k-NN interpolation (MODEL_PLAN.md §4.6: 2,500 -> 8,192 or full mesh).

    Args:
        src_xyz:  (B, N_s, 3)
        src_vals: (B, N_s, C)
        tgt_xyz:  (B, N_t, 3)
    Returns:
        (B, N_t, C) interpolated values.
    """
    k = min(k, src_xyz.shape[1])
    d = torch.cdist(tgt_xyz, src_xyz)                             # (B, N_t, N_s)
    dists, idx = torch.topk(d, k=k, dim=-1, largest=False)        # (B, N_t, k)
    weights = 1.0 / (dists + eps)
    weights = weights / weights.sum(dim=-1, keepdim=True)         # (B, N_t, k)
    b, n_t, _ = idx.shape
    c = src_vals.shape[-1]
    gathered = torch.gather(
        src_vals.unsqueeze(1).expand(b, n_t, -1, c),
        dim=2,
        index=idx.unsqueeze(-1).expand(b, n_t, k, c),
    )                                                             # (B, N_t, k, C)
    return (gathered * weights.unsqueeze(-1)).sum(dim=2)
