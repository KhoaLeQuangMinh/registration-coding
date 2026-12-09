"""PyTorch Dataset for compact synthetic data (SimulationApp compact_export.py -> MODEL_IO.md / MODEL_PLAN.md).

Supports:
  - Patient-level splits (`cases` list).
  - Exact cloud cleaning (`dedup -> SOR -> deterministic FPS to N_c = 1,024`).
  - MODEL_IO.md §6 augmentation (preop-side rotation Q, +-1 mm point jitter, NO scale augmentation).
  - Stage 2 bridge (`q = R_hat^T (c / sigma_hat - t_hat)`): uses either cached Stage 1 predictions
    or ground-truth (sigma_true, R_true, t_true) plus calibrated pose + scale noise.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from model.data.cleaning import clean_cloud, farthest_point_sample_np


@dataclass(frozen=True)
class PoseScaleNoise:
    """Noise added to ground-truth (R_true, t_true, sigma_true) during Stage 2 training before Stage 1 exists.

    Starting guesses from MODEL_PLAN.md §6: 5 deg rotation, 5 mm translation, 5% log-normal scale (about lens).
    """
    rot_deg: float = 5.0
    trans_mm: float = 5.0
    sigma_frac: float = 0.05


def list_cases(root: Path) -> list[str]:
    """Return sorted unique case names present in `<root>/cases/*.npz`."""
    return sorted(p.stem for p in (Path(root) / "cases").glob("*.npz"))


def split_cases(root: Path, val_count: int = 2, seed: int = 0) -> tuple[list[str], list[str]]:
    """Deterministic patient-level train / val split."""
    cases = list_cases(root)
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(cases))
    val = sorted(perm[:val_count])
    train = sorted(perm[val_count:])
    return train, val


def _random_small_rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    if max_deg <= 0.0:
        return np.eye(3, dtype=np.float64)
    axis = rng.normal(size=3)
    norm = np.linalg.norm(axis)
    axis = axis / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])
    angle = np.radians(float(rng.normal(0.0, max_deg / 2.0)))
    angle = float(np.clip(angle, -np.radians(max_deg), np.radians(max_deg)))
    return Rotation.from_rotvec(axis * angle).as_matrix()


class CompactDeformDataset(Dataset):
    """Compact synthetic dataset serving both Stage 1 (Scale+Rigid) and Stage 2 (Deformation Decoder)."""

    def __init__(
        self,
        root: str | Path,
        cases: list[str] | None = None,
        sample_indices: list[int] | None = None,
        n_preop: int = 2500,
        n_cloud: int = 1024,
        augment: bool = False,
        pose_noise: PoseScaleNoise | None = None,
        cached_stage1: dict[int, dict[str, np.ndarray | float]] | None = None,
        min_cloud_points: int = 256,
        seed: int = 0,
    ):
        self.root = Path(root)
        self.n_preop = int(n_preop)
        self.n_cloud = int(n_cloud)
        self.augment = bool(augment)
        self.pose_noise = pose_noise
        self.cached_stage1 = cached_stage1
        self.min_cloud_points = int(min_cloud_points)
        self.seed = int(seed)

        # Discover samples from index.csv (fast) or glob
        allowed_cases = set(cases) if cases is not None else None
        allowed_idx = set(sample_indices) if sample_indices is not None else None
        self.samples: list[Path] = []
        index_csv = self.root / "index.csv"
        if index_csv.exists():
            with index_csv.open("r", newline="") as f:
                for row in csv.DictReader(f):
                    idx = int(row["index"])
                    case = str(row["case"])
                    if allowed_cases is not None and case not in allowed_cases:
                        continue
                    if allowed_idx is not None and idx not in allowed_idx:
                        continue
                    p = self.root / "samples" / f"{idx:06d}.npz"
                    if p.exists():
                        self.samples.append(p)
        else:
            for p in sorted((self.root / "samples").glob("*.npz")):
                idx = int(p.stem)
                if allowed_idx is not None and idx not in allowed_idx:
                    continue
                if allowed_cases is not None:
                    with np.load(p, allow_pickle=False) as d:
                        if str(d["case"]) not in allowed_cases:
                            continue
                self.samples.append(p)

        # Cache shared per-case, per-deformation, and per-sample cleaned FPS arrays in RAM
        self._cases: dict[str, dict[str, np.ndarray]] = {}
        self._defs: dict[int, dict[str, np.ndarray]] = {}
        self._sample_cache: dict[int, dict[str, Any]] = {}

    def _get_case(self, case: str) -> dict[str, np.ndarray]:
        if case not in self._cases:
            with np.load(self.root / "cases" / f"{case}.npz", allow_pickle=False) as d:
                self._cases[case] = {k: d[k] for k in d.files}
        return self._cases[case]

    def _get_def(self, k: int) -> dict[str, np.ndarray]:
        if k not in self._defs:
            with np.load(self.root / "deformations" / f"{k:06d}.npz", allow_pickle=False) as d:
                self._defs[k] = {f: d[f] for f in d.files}
        return self._defs[k]

    def _get_sample(self, i: int) -> dict[str, Any]:
        """Load, clean (dedup -> SOR), and FPS-subsample once per sample (FPS is similarity-invariant)."""
        if i not in self._sample_cache:
            with np.load(self.samples[i], allow_pickle=False) as s:
                sample_idx = int(s["index"])
                case = str(s["case"])
                def_k = int(s["deformation_k"])
                cloud_raw = s["cloud"].astype(np.float64)
                R_true = s["R_true"].astype(np.float64)
                t_true = s["t_true"].astype(np.float64)
                sigma_true = float(s["sigma_true"])
                visible_dense = s["visible"].astype(bool)
            cloud_clean = clean_cloud(cloud_raw, k=20, std_ratio=2.0)
            q_ref = (cloud_clean / max(sigma_true, 1e-6) - t_true[None, :]) @ R_true
            fps_idx, _ = farthest_point_sample_np(q_ref, self.n_cloud, anchor_origin=True)
            self._sample_cache[i] = {
                "index": sample_idx,
                "case": case,
                "def_k": def_k,
                "cloud_fps_cam": cloud_clean[fps_idx].astype(np.float64),
                "n_clean_cloud": int(len(cloud_clean)),
                "R_true": R_true,
                "t_true": t_true,
                "sigma_true": sigma_true,
                "visible_dense": visible_dense,
            }
        return self._sample_cache[i]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict[str, Any]:
        # Deterministic RNG during eval; varied across epochs when augment=True
        if self.augment:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng([self.seed, 100_003, i])

        sc = self._get_sample(i)
        sample_idx = sc["index"]
        case = sc["case"]
        def_k = sc["def_k"]
        cloud_fps_cam = sc["cloud_fps_cam"].copy()
        n_clean_cloud = sc["n_clean_cloud"]
        R_true = sc["R_true"].copy()
        t_true = sc["t_true"].copy()
        sigma_true = sc["sigma_true"]
        visible_dense = sc["visible_dense"]

        c = self._get_case(case)
        d = self._get_def(def_k)

        # Dense preop surface samples + exact shape-only deformed positions z_i
        x_dense = c["dense_points"].astype(np.float64)
        n_dense = c["dense_normals"].astype(np.float64)
        tri = c["triangles"][c["dense_tri_id"]]
        b = c["dense_bary"].astype(np.float64)
        z_v = d["z_vertices"].astype(np.float64)
        z_dense = b[:, 0:1] * z_v[tri[:, 0]] + b[:, 1:2] * z_v[tri[:, 1]] + b[:, 2:3] * z_v[tri[:, 2]]

        # Draw N_preop points from dense surface (already uniform via 0.6 mm voxel thinning)
        n_avail = len(x_dense)
        if n_avail >= self.n_preop:
            sel = rng.choice(n_avail, size=self.n_preop, replace=False)
        else:
            sel = np.pad(np.arange(n_avail), (0, self.n_preop - n_avail), mode="wrap")
        x_clean = x_dense[sel].copy()
        normals = n_dense[sel].copy()
        z_clean = z_dense[sel].copy()
        d_shape_true = z_clean - x_clean
        visible = visible_dense[sel].copy()

        # Augmentation (MODEL_IO.md §6): preop-side rotation Q + +-1 mm noise; NO scale augmentation
        x_in = x_clean.copy()
        c_raw_fps = cloud_fps_cam.copy()
        Q = np.eye(3, dtype=np.float64)
        if self.augment:
            euler = np.clip(rng.normal(0.0, 0.06, size=3), -0.18, 0.18)
            Q = Rotation.from_euler("zyx", euler).as_matrix()
            x_clean = x_clean @ Q.T
            z_clean = z_clean @ Q.T
            d_shape_true = d_shape_true @ Q.T
            normals = normals @ Q.T
            R_true = R_true @ Q.T
            # Add +-1 mm uniform jitter to network inputs only (targets stay clean)
            x_in = x_clean + (rng.random(x_clean.shape) - 0.5) * 0.002
            c_raw_fps = c_raw_fps + (rng.random(c_raw_fps.shape) - 0.5) * 0.002

        # Stage 1 outputs (cached predictions, or ground truth + calibrated noise)
        if self.cached_stage1 is not None and sample_idx in self.cached_stage1:
            pred = self.cached_stage1[sample_idx]
            sigma_hat = float(pred["sigma_hat"])
            R_hat = np.asarray(pred["R_hat"], dtype=np.float64) @ Q.T
            t_hat = np.asarray(pred["t_hat"], dtype=np.float64)
        else:
            sigma_hat = sigma_true
            R_hat = R_true.copy()
            t_hat = t_true.copy()
            if self.pose_noise is not None:
                if self.pose_noise.sigma_frac > 0:
                    sigma_hat = sigma_true * float(np.exp(rng.normal(0.0, self.pose_noise.sigma_frac)))
                if self.pose_noise.rot_deg > 0:
                    dR = _random_small_rotation(rng, self.pose_noise.rot_deg)
                    R_hat = dR @ R_true
                if self.pose_noise.trans_mm > 0:
                    dt = rng.normal(0.0, self.pose_noise.trans_mm * 1e-3 / 2.0, size=3)
                    dt = np.clip(dt, -self.pose_noise.trans_mm * 1e-3, self.pose_noise.trans_mm * 1e-3)
                    t_hat = t_true + dt

        # Bridge (MODEL_PLAN.md §4.4): rescale about lens -> CT frame
        c_corr_fps = c_raw_fps / max(sigma_hat, 1e-6)
        q_fps = (c_corr_fps - t_hat[None, :]) @ R_hat

        # Ground-truth deformed liver in camera frame, and Stage 2 target displacement in CT frame
        y_cam_true = (z_clean @ R_true.T) + t_true[None, :]
        d_target = (y_cam_true - t_hat[None, :]) @ R_hat - x_clean

        return {
            "index": sample_idx,
            "case": case,
            "preop_xyz": torch.from_numpy(x_in.astype(np.float32)),           # (N_p, 3) CT frame, m
            "preop_xyz_clean": torch.from_numpy(x_clean.astype(np.float32)),  # (N_p, 3) CT frame, m
            "preop_normals": torch.from_numpy(normals.astype(np.float32)),    # (N_p, 3)
            "cloud_ct": torch.from_numpy(q_fps.astype(np.float32)),           # (N_c, 3) CT frame, m
            "cloud_cam": torch.from_numpy(c_raw_fps.astype(np.float32)),      # (N_c, 3) camera frame, m (for scale head)
            "d_target": torch.from_numpy(d_target.astype(np.float32)),        # (N_p, 3) CT frame, m
            "d_shape_true": torch.from_numpy(d_shape_true.astype(np.float32)),# (N_p, 3) CT frame, m
            "y_cam_true": torch.from_numpy(y_cam_true.astype(np.float32)),    # (N_p, 3) camera frame, m
            "visible": torch.from_numpy(visible.astype(np.bool_)),            # (N_p,)
            "R_hat": torch.from_numpy(R_hat.astype(np.float32)),              # (3, 3)
            "t_hat": torch.from_numpy(t_hat.astype(np.float32)),              # (3,)
            "sigma_hat": torch.tensor(sigma_hat, dtype=torch.float32),
            "R_true": torch.from_numpy(R_true.astype(np.float32)),
            "t_true": torch.from_numpy(t_true.astype(np.float32)),
            "sigma_true": torch.tensor(sigma_true, dtype=torch.float32),
            "n_clean_cloud": n_clean_cloud,
        }
