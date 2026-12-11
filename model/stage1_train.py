"""Stage 1 trainer & predictor: ScaleHead (A) + Self-P2IR Lepard rigid matcher (B) trained FROM SCRATCH
on compact synthetic data (MODEL_PLAN.md §4.2, §4.3, §5, §6).

Runs inside the isolated `self-p2ir` conda environment (Python 3.8 + compiled cpp_wrappers) without modifying
the read-only Self-P2IR repository.

Pipeline:
  1. Train ScaleHead (un-centered camera-frame cloud + CT preop + 6 summary scalars -> log_sigma)
     and report the scalars-only baseline alongside it.
  2. Build KPConv multi-scale grids on (preop_xyz, cloud_cam / sigma_hat) using exact DEFORMED
     correspondences R_true (x + d) + t_true <-> cloud_corrected, and train Lepard rigid matcher
     from scratch with focal matching loss + pose point loss.
  3. Cache frozen Stage 1 predictions (sigma_hat, R_hat, t_hat) for:
       - all samples in the compact dataset -> <out>/stage1_synth_preds.npz
       - all real frames in P2I-LReg        -> <out>/stage1_p2ilreg_preds.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Ensure Self-P2IR (read-only) is importable
SELF_P2IR_ROOT = Path(os.environ.get("SELF_P2IR_ROOT", "/data/khoalq/registration/third_party/Self-P2IR"))
if str(SELF_P2IR_ROOT) not in sys.path:
    sys.path.insert(0, str(SELF_P2IR_ROOT))

from configs.models import architectures  # noqa: E402
from datasets.dataloader import batch_grid_subsampling_kpconv, batch_neighbors_kpconv  # noqa: E402
from datasets.dataset_utils import multual_nn_correspondence  # noqa: E402
from lib.loss import MatchMotionLoss  # noqa: E402
from models.lepard.lepard import Pipeline  # noqa: E402

from model.data.cleaning import clean_cloud, farthest_point_sample_np  # noqa: E402
from model.nets.scale_head import ScaleHead  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    tr = float(np.trace(R_pred.T @ R_gt))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))


def load_lepard_config(config_path: Path) -> edict:
    def _join(loader, node):
        return "_".join(str(i) for i in loader.construct_sequence(node))
    yaml.add_constructor("!join", _join)
    with config_path.open("r") as f:
        cfg = yaml.load(f, Loader=yaml.Loader)
    cfg = edict(cfg)
    cfg.dataset = "syn"
    cfg.kpfcn_config.architecture = architectures["syn"]
    # Tighter mutual-NN coarse match radius (15 mm ~ 3.5x the 4 mm coarse grid) prevents far boundary outliers
    cfg.kpfcn_config.coarse_match_radius = 0.015
    # Keep Procrustes numerically safe on small pilots
    cfg.coarse_transformer.procrustes.max_condition_num = 30
    return cfg


def load_compact_records(root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, np.ndarray]], Dict[int, Dict[str, np.ndarray]]]:
    """Load all compact samples + shared case/deformation dicts into RAM (fast for pilots)."""
    cases: Dict[str, Dict[str, np.ndarray]] = {}
    defs: Dict[int, Dict[str, np.ndarray]] = {}
    samples: List[Dict[str, Any]] = []

    index_csv = root / "index.csv"
    paths: List[Path] = []
    if index_csv.exists():
        with index_csv.open("r", newline="") as f:
            for row in csv.DictReader(f):
                p = root / "samples" / f"{int(row['index']):06d}.npz"
                if p.exists():
                    paths.append(p)
    else:
        paths = sorted((root / "samples").glob("*.npz"))

    for p in paths:
        with np.load(p, allow_pickle=False) as s:
            idx = int(s["index"])
            case = str(s["case"])
            def_k = int(s["deformation_k"])
            cloud_clean = clean_cloud(s["cloud"].astype(np.float64), k=20, std_ratio=2.0)
            _, cloud_1024 = farthest_point_sample_np(cloud_clean, 1024, anchor_origin=False)
            K_mat = s["K"].astype(np.float64)
            img_w = float(s["mask"].shape[1])
            samples.append({
                "index": idx,
                "case": case,
                "def_k": def_k,
                "cloud_clean": cloud_clean.astype(np.float32),
                "cloud_1024": cloud_1024.astype(np.float32),
                "R_true": s["R_true"].astype(np.float32),
                "t_true": s["t_true"].astype(np.float32),
                "sigma_true": float(s["sigma_true"]),
                "fx_over_w": float(K_mat[0, 0] / max(img_w, 1.0)),
            })
        if case not in cases:
            with np.load(root / "cases" / f"{case}.npz", allow_pickle=False) as c:
                cases[case] = {k: c[k] for k in c.files}
        if def_k not in defs:
            with np.load(root / "deformations" / f"{def_k:06d}.npz", allow_pickle=False) as d:
                defs[def_k] = {k: d[k] for k in d.files}
    return samples, cases, defs


def sample_fixed_points(pts: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(pts) >= n:
        return pts[rng.choice(len(pts), size=n, replace=False)]
    if len(pts) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    return np.pad(pts, ((0, n - len(pts)), (0, 0)), mode="wrap")


def train_scale_head(
    train_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    cases: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    epochs: int = 120,
    lr: float = 1e-3,
    scalars_only: bool = False,
    seed: int = 0,
) -> Tuple[ScaleHead, Dict[str, float]]:
    """Train ScaleHead (A) on un-centered camera-frame clouds + CT preop points."""
    seed_everything(seed)
    head = ScaleHead(scalars_only=scalars_only).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Pre-sample 1,024 fixed preop points per case for fast scale training
    rng = np.random.default_rng(seed)
    case_preop = {k: sample_fixed_points(v["dense_points"].astype(np.float32), 1024, rng) for k, v in cases.items()}

    def _make_tensors(items: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_cam = torch.from_numpy(np.stack([it["cloud_1024"] for it in items])).to(device)
        p_xyz = torch.from_numpy(np.stack([case_preop[it["case"]] for it in items])).to(device)
        fxw = torch.tensor([[it["fx_over_w"]] for it in items], dtype=torch.float32, device=device)
        log_s = torch.tensor([[np.log(it["sigma_true"])] for it in items], dtype=torch.float32, device=device)
        return c_cam, p_xyz, fxw, log_s

    tr_c, tr_p, tr_f, tr_y = _make_tensors(train_samples)
    va_c, va_p, va_f, va_y = _make_tensors(val_samples)

    best_va = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        head.train()
        # Small preop-side rotation augmentation (MODEL_IO §6, NO scale aug!)
        perm = torch.randperm(len(train_samples), device=device)
        for start in range(0, len(train_samples), 16):
            idx = perm[start : start + 16]
            c_b = tr_c[idx] + (torch.rand_like(tr_c[idx]) - 0.5) * 0.002
            p_b = tr_p[idx] + (torch.rand_like(tr_p[idx]) - 0.5) * 0.002
            out = head(c_b, p_b, fx_over_w=tr_f[idx])
            loss = (out["log_sigma"] - tr_y[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            va_out = head(va_c, va_p, fx_over_w=va_f)
            va_l1 = (va_out["log_sigma"] - va_y).abs().mean().item()
            if va_l1 < best_va:
                best_va = va_l1
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        tr_out = head(tr_c, tr_p, fx_over_w=tr_f)
        va_out = head(va_c, va_p, fx_over_w=va_f)
        tr_rel = ((tr_out["sigma"] / torch.exp(tr_y)) - 1.0).abs().mean().item() * 100.0
        va_rel = ((va_out["sigma"] / torch.exp(va_y)) - 1.0).abs().mean().item() * 100.0
        metrics = {
            "scalars_only": bool(scalars_only),
            "train_log_l1": float((tr_out["log_sigma"] - tr_y).abs().mean().item()),
            "val_log_l1": float((va_out["log_sigma"] - va_y).abs().mean().item()),
            "train_rel_pct": float(tr_rel),
            "val_rel_pct": float(va_rel),
        }
    return head, metrics


def build_kpconv_batch(
    src_list: List[np.ndarray],
    tgt_list: List[np.ndarray],
    kpfcn_cfg: edict,
    neighborhood_limits: List[int],
    rot_list: Optional[List[np.ndarray]] = None,
    trn_list: Optional[List[np.ndarray]] = None,
    src_deformed_list: Optional[List[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Build the exact KPFCN + Lepard input dict using cpp_wrappers, with DEFORMED coarse correspondences."""
    batched_points_list = []
    batched_features_list = []
    batched_lengths_list = []
    for s_pts, t_pts in zip(src_list, tgt_list):
        batched_points_list.append(s_pts.astype(np.float32))
        batched_points_list.append(t_pts.astype(np.float32))
        batched_features_list.append(np.ones((len(s_pts), 1), dtype=np.float32))
        batched_features_list.append(np.ones((len(t_pts), 1), dtype=np.float32))
        batched_lengths_list.append(len(s_pts))
        batched_lengths_list.append(len(t_pts))

    batched_points = torch.from_numpy(np.concatenate(batched_points_list, axis=0))
    batched_features = torch.from_numpy(np.concatenate(batched_features_list, axis=0))
    batched_lengths = torch.from_numpy(np.array(batched_lengths_list, dtype=np.int32))

    r_normal = kpfcn_cfg.first_subsampling_dl * kpfcn_cfg.conv_radius
    layer_blocks = []
    layer = 0
    input_points, input_neighbors, input_pools, input_upsamples, input_batches_len = [], [], [], [], []

    for block_i, block in enumerate(kpfcn_cfg.architecture):
        if "global" in block or "upsample" in block:
            break
        if not ("pool" in block or "strided" in block):
            layer_blocks.append(block)
            if block_i < len(kpfcn_cfg.architecture) - 1 and not ("upsample" in kpfcn_cfg.architecture[block_i + 1]):
                continue
        if layer_blocks:
            r = r_normal * kpfcn_cfg.deform_radius / kpfcn_cfg.conv_radius if any("deformable" in b for b in layer_blocks[:-1]) else r_normal
            conv_i = batch_neighbors_kpconv(batched_points, batched_points, batched_lengths, batched_lengths, r, neighborhood_limits[layer])
        else:
            conv_i = torch.zeros((0, 1), dtype=torch.int64)

        if "pool" in block or "strided" in block:
            dl = 2.0 * r_normal / kpfcn_cfg.conv_radius
            pool_p, pool_b = batch_grid_subsampling_kpconv(batched_points, batched_lengths, sampleDl=dl)
            r = r_normal * kpfcn_cfg.deform_radius / kpfcn_cfg.conv_radius if "deformable" in block else r_normal
            pool_i = batch_neighbors_kpconv(pool_p, batched_points, pool_b, batched_lengths, r, neighborhood_limits[layer])
            up_i = batch_neighbors_kpconv(batched_points, pool_p, batched_lengths, pool_b, 2.0 * r, neighborhood_limits[layer])
        else:
            pool_i = torch.zeros((0, 1), dtype=torch.int64)
            pool_p = torch.zeros((0, 3), dtype=torch.float32)
            pool_b = torch.zeros((0,), dtype=torch.int64)
            up_i = torch.zeros((0, 1), dtype=torch.int64)

        input_points.append(batched_points.float())
        input_neighbors.append(conv_i.long())
        input_pools.append(pool_i.long())
        input_upsamples.append(up_i.long())
        input_batches_len.append(batched_lengths)
        batched_points, batched_lengths = pool_p, pool_b
        r_normal *= 2.0
        layer += 1
        layer_blocks = []

    coarse_level = kpfcn_cfg.coarse_level
    pts_num_coarse = input_batches_len[coarse_level].view(-1, 2)
    b_size = pts_num_coarse.shape[0]
    src_pts_max, tgt_pts_max = int(pts_num_coarse[:, 0].max()), int(pts_num_coarse[:, 1].max())
    coarse_pcd = input_points[coarse_level]

    src_mask = torch.zeros((b_size, src_pts_max), dtype=torch.bool)
    tgt_mask = torch.zeros((b_size, tgt_pts_max), dtype=torch.bool)
    src_ind_coarse_split, tgt_ind_coarse_split = [], []
    src_ind_coarse, tgt_ind_coarse = [], []
    coarse_matches = []
    accumu = 0

    for entry_id, cnt in enumerate(pts_num_coarse):
        n_s, n_t = int(cnt[0]), int(cnt[1])
        src_mask[entry_id, :n_s] = True
        tgt_mask[entry_id, :n_t] = True
        src_ind_coarse_split.append(torch.arange(n_s) + entry_id * src_pts_max)
        tgt_ind_coarse_split.append(torch.arange(n_t) + entry_id * tgt_pts_max)
        src_ind_coarse.append(torch.arange(n_s) + accumu)
        tgt_ind_coarse.append(torch.arange(n_t) + accumu + n_s)

        if rot_list is not None and trn_list is not None:
            c_src = coarse_pcd[accumu : accumu + n_s].numpy()
            c_tgt = coarse_pcd[accumu + n_s : accumu + n_s + n_t].numpy()
            # CRITICAL FIX: map coarse preop points through TRUE DEFORMATION before matching!
            if src_deformed_list is not None:
                tree = cKDTree(src_list[entry_id])
                _, nn_idx = tree.query(c_src, k=1)
                c_src_def = src_deformed_list[entry_id][nn_idx]
            else:
                c_src_def = c_src
            R_gt = rot_list[entry_id]
            t_gt = trn_list[entry_id].reshape(1, 3)
            s_wrapped = c_src_def @ R_gt.T + t_gt
            cm = multual_nn_correspondence(s_wrapped, c_tgt, search_radius=float(kpfcn_cfg.coarse_match_radius))
            cm_t = torch.from_numpy(cm).long() if cm.size > 0 else torch.zeros((2, 0), dtype=torch.long)
            coarse_matches.append(cm_t)
        accumu += n_s + n_t

    out: Dict[str, Any] = {
        "points": input_points,
        "neighbors": input_neighbors,
        "pools": input_pools,
        "upsamples": input_upsamples,
        "features": batched_features.float(),
        "stack_lengths": input_batches_len,
        "src_mask": src_mask,
        "tgt_mask": tgt_mask,
        "src_ind_coarse_split": torch.cat(src_ind_coarse_split),
        "tgt_ind_coarse_split": torch.cat(tgt_ind_coarse_split),
        "src_ind_coarse": torch.cat(src_ind_coarse),
        "tgt_ind_coarse": torch.cat(tgt_ind_coarse),
        "batched_src_pcd": torch.from_numpy(np.stack(src_list).astype(np.float32)),
        "batched_tgt_pcd": torch.from_numpy(np.stack(tgt_list).astype(np.float32)),
    }
    if rot_list is not None and trn_list is not None:
        out["batched_rot"] = torch.from_numpy(np.stack(rot_list).astype(np.float32))
        out["batched_trn"] = torch.from_numpy(np.stack([t.reshape(3, 1) for t in trn_list]).astype(np.float32))
        out["coarse_matches"] = coarse_matches
    return out


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, list):
            out[k] = [x.to(device) if isinstance(x, torch.Tensor) else x for x in v]
        elif isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def compute_match_loss_and_metrics(
    pred: Dict[str, Any],
    criterion: MatchMotionLoss,
) -> Dict[str, Any]:
    """Use Self-P2IR's exact MatchMotionLoss (dual-softmax positive-only focal loss + position_layers)."""
    loss_info = criterion(pred)
    with torch.no_grad():
        R_pred = pred["R_s2t_pred"]
        t_pred = pred["t_s2t_pred"]
        R_gt = pred["batched_rot"]
        t_gt = pred["batched_trn"]
        src = pred["batched_src_pcd"]
        p_pred = torch.bmm(src, R_pred.transpose(1, 2)) + t_pred.transpose(1, 2)
        p_gt = torch.bmm(src, R_gt.transpose(1, 2)) + t_gt.transpose(1, 2)
        pose_mm = torch.sqrt(((p_pred - p_gt) ** 2).sum(dim=-1) + 1e-12).mean() * 1000.0
    return {
        "total": loss_info["rigid_loss"],
        "focal": loss_info["focal_coarse"],
        "recall": loss_info["recall_coarse"],
        "precision": loss_info["precision_coarse"],
        "pose_mm": pose_mm,
    }


def evaluate_stage1_on_records(
    records: List[Dict[str, Any]],
    cases: Dict[str, Dict[str, np.ndarray]],
    scale_head: Optional[ScaleHead],
    posenet: Pipeline,
    lepard_cfg: edict,
    neighborhood_limits: List[int],
    n_pts: int,
    device: torch.device,
    use_true_sigma: bool = False,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, float]]:
    """Run frozen Stage 1 (ScaleHead + Lepard) on compact records and return cached predictions + metrics."""
    if scale_head is not None:
        scale_head.eval()
    posenet.eval()
    rng = np.random.default_rng(0)
    preds: Dict[int, Dict[str, Any]] = {}
    rres, rtes, scale_errs, scale_log_l1s, pose_errs = [], [], [], [], []

    with torch.no_grad():
        for rec in records:
            c_case = cases[rec["case"]]
            preop_full = sample_fixed_points(c_case["dense_points"].astype(np.float32), n_pts, rng)
            if use_true_sigma or scale_head is None:
                sigma_hat = float(rec["sigma_true"])
            else:
                preop_1024 = preop_full[:1024]
                c_1024 = torch.from_numpy(rec["cloud_1024"]).unsqueeze(0).to(device)
                p_1024 = torch.from_numpy(preop_1024).unsqueeze(0).to(device)
                f_1 = torch.tensor([[rec["fx_over_w"]]], dtype=torch.float32, device=device)
                s_out = scale_head(c_1024, p_1024, fx_over_w=f_1)
                sigma_hat = float(s_out["sigma"].item())

            cloud_full = sample_fixed_points(rec["cloud_clean"], n_pts, rng)
            cloud_corr = (cloud_full / max(sigma_hat, 1e-6)).astype(np.float32)
            batch = build_kpconv_batch([preop_full], [cloud_corr], lepard_cfg.kpfcn_config, neighborhood_limits)
            batch = move_batch_to_device(batch, device)
            p_out = posenet(batch)
            R_hat = p_out["R_s2t_pred"][0].cpu().numpy().astype(np.float64)
            t_hat = p_out["t_s2t_pred"][0].cpu().numpy().reshape(3).astype(np.float64)

            preds[rec["index"]] = {"sigma_hat": sigma_hat, "R_hat": R_hat, "t_hat": t_hat}
            R_gt, t_gt = rec["R_true"].astype(np.float64), rec["t_true"].astype(np.float64)
            rres.append(rotation_error_deg(R_hat, R_gt))
            rtes.append(float(np.linalg.norm(t_hat - t_gt) * 1000.0))
            scale_errs.append(abs(sigma_hat / rec["sigma_true"] - 1.0) * 100.0)
            scale_log_l1s.append(abs(np.log(max(sigma_hat, 1e-6)) - np.log(max(rec["sigma_true"], 1e-6))))
            p_pred = preop_full.astype(np.float64) @ R_hat.T + t_hat[None, :]
            p_gt = preop_full.astype(np.float64) @ R_gt.T + t_gt[None, :]
            pose_errs.append(float(np.linalg.norm(p_pred - p_gt, axis=1).mean() * 1000.0))

    metrics = {
        "rre_deg": float(np.mean(rres)),
        "rre_med_deg": float(np.median(rres)),
        "rte_mm": float(np.mean(rtes)),
        "rte_med_mm": float(np.median(rtes)),
        "scale_log_l1": float(np.mean(scale_log_l1s)),
        "scale_rel_pct": float(np.mean(scale_errs)),
        "pose_pt_mm": float(np.mean(pose_errs)),
        "pose_pt_med_mm": float(np.median(pose_errs)),
    }
    return preds, metrics


def cache_stage1_on_p2ilreg(
    real_root: Path,
    scale_head: ScaleHead,
    posenet: Pipeline,
    lepard_cfg: edict,
    neighborhood_limits: List[int],
    n_pts: int,
    device: torch.device,
    out_npz: Path,
) -> int:
    """Run frozen Stage 1 on all real P2I-LReg frames and save cached (sigma_hat, R_hat, t_hat) per frame."""
    import open3d as o3d

    scale_head.eval()
    posenet.eval()
    rng = np.random.default_rng(0)
    keys, sigmas, rots, trans = [], [], [], []

    with torch.no_grad():
        for pdir in sorted(real_root.iterdir()):
            if not pdir.is_dir() or not pdir.name.isdigit():
                continue
            mesh_path = pdir / "model" / "reconstructed_mesh_world_m.obj"
            if not mesh_path.exists():
                continue
            mesh = o3d.io.read_triangle_mesh(str(mesh_path))
            o3d.utility.random.seed(0)
            pcd = mesh.sample_points_uniformly(200000).voxel_down_sample(voxel_size=0.0006)
            preop_dense = np.asarray(pcd.points, dtype=np.float64)
            ct_origin = preop_dense.mean(0)
            preop_ct = (preop_dense - ct_origin).astype(np.float32)
            preop_full = sample_fixed_points(preop_ct, n_pts, rng)
            p_1024 = torch.from_numpy(preop_full[:1024]).unsqueeze(0).to(device)
            cam_k = np.array(yaml.safe_load(open(pdir / "real/CAM_K.yml"))["00000"][0]["cam_K"], float).reshape(3, 3)
            img_w = 3840.0 if pdir.name == "05" else 1920.0
            f_1 = torch.tensor([[float(cam_k[0, 0] / img_w)]], dtype=torch.float32, device=device)

            frames = []
            for split in ("test_real", "train_real"):
                f = pdir / f"{split}.txt"
                if f.exists():
                    frames.extend(line.strip() for line in f.read_text().splitlines() if line.strip())
            for name in frames:
                ply_path = pdir / "real" / "liverPcds" / f"{name}.ply"
                if not ply_path.exists():
                    continue
                raw = o3d.io.read_point_cloud(str(ply_path))
                pts_m = np.asarray(raw.points, dtype=np.float64) / 1000.0
                # Subtract lens point (most frequent background coordinate; MODEL_IO §4.2)
                sub = pts_m[::8]
                vals, counts = np.unique(np.round(sub, 5), axis=0, return_counts=True)
                lens = vals[int(np.argmax(counts))]
                liver_pts = sub[np.linalg.norm(sub - lens[None, :], axis=1) > 1e-4] - lens[None, :]
                if len(liver_pts) < 50:
                    continue
                if np.median(liver_pts[:, 2]) < 0:
                    liver_pts = -liver_pts
                cloud_clean = clean_cloud(liver_pts, k=20, std_ratio=2.0).astype(np.float32)
                _, c_1024_np = farthest_point_sample_np(cloud_clean, 1024, anchor_origin=False)
                c_1024 = torch.from_numpy(c_1024_np.astype(np.float32)).unsqueeze(0).to(device)

                sigma_hat = float(scale_head(c_1024, p_1024, fx_over_w=f_1)["sigma"].item())
                cloud_full = sample_fixed_points(cloud_clean, n_pts, rng)
                cloud_corr = (cloud_full / max(sigma_hat, 1e-6)).astype(np.float32)
                batch = build_kpconv_batch([preop_full], [cloud_corr], lepard_cfg.kpfcn_config, neighborhood_limits)
                batch = move_batch_to_device(batch, device)
                p_out = posenet(batch)
                R_hat = p_out["R_s2t_pred"][0].cpu().numpy().astype(np.float64)
                t_hat = p_out["t_s2t_pred"][0].cpu().numpy().reshape(3).astype(np.float64)

                keys.append(f"{pdir.name}/{name}")
                sigmas.append(sigma_hat)
                rots.append(R_hat)
                trans.append(t_hat)

    np.savez_compressed(
        out_npz,
        keys=np.array(keys),
        sigma_hat=np.array(sigmas, dtype=np.float64),
        R_hat=np.stack(rots, axis=0) if rots else np.zeros((0, 3, 3)),
        t_hat=np.stack(trans, axis=0) if trans else np.zeros((0, 3)),
    )
    return len(keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "overfit"], default="train")
    ap.add_argument("--overfit-n", type=int, default=16)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--real", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-cases", type=int, default=2)
    ap.add_argument("--n-pts", type=int, default=4096, help="Points per cloud for KPConv (4096/8192)")
    ap.add_argument("--scale-epochs", type=int, default=120)
    ap.add_argument("--rigid-epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    print("Loading compact dataset into RAM...", flush=True)
    samples, cases, defs = load_compact_records(args.data)

    if args.mode == "overfit":
        train_samples = samples[: args.overfit_n]
        val_samples = train_samples
        train_case_set = {s["case"] for s in train_samples}
        val_case_set = train_case_set
        scale_head = None
        scalar_metrics, scale_metrics = {}, {}
        print(f"Stage 1B OVERFIT mode | n={len(train_samples)} samples ({sorted(train_case_set)})", flush=True)
    else:
        all_cases = sorted(cases.keys())
        rng_split = np.random.default_rng(args.seed)
        perm = list(rng_split.permutation(all_cases))
        val_case_set = set(sorted(perm[: args.val_cases]))
        train_case_set = set(sorted(perm[args.val_cases :]))
        train_samples = [s for s in samples if s["case"] in train_case_set]
        val_samples = [s for s in samples if s["case"] in val_case_set]
        print(f"Stage 1 split | train={len(train_samples)} ({sorted(train_case_set)}) | val={len(val_samples)} ({sorted(val_case_set)})", flush=True)

        # --- 1A. Train ScaleHead + scalars-only baseline ---
        print("\n=== Stage 1A: Training ScaleHead (full + scalars-only baseline) ===", flush=True)
        _, scalar_metrics = train_scale_head(train_samples, val_samples, cases, device,
                                             epochs=args.scale_epochs, scalars_only=True, seed=args.seed)
        scale_head, scale_metrics = train_scale_head(train_samples, val_samples, cases, device,
                                                     epochs=args.scale_epochs, scalars_only=False, seed=args.seed)
        print("ScaleHead (scalars only):", json.dumps(scalar_metrics), flush=True)
        print("ScaleHead (PointNet+scalars):", json.dumps(scale_metrics), flush=True)
        torch.save(scale_head.state_dict(), args.out / "scale_head.pt")

    # --- 1B. Train Lepard Rigid Matcher FROM SCRATCH using Self-P2IR's exact MatchMotionLoss ---
    print("\n=== Stage 1B: Training Lepard Rigid Matcher from scratch ===", flush=True)
    lepard_cfg = load_lepard_config(SELF_P2IR_ROOT / "configs/train/main_config.yaml")
    posenet = Pipeline(lepard_cfg).to(device)
    criterion = MatchMotionLoss(lepard_cfg["train_loss"])
    n_params = sum(p.numel() for p in posenet.parameters()) / 1e6
    print(
        f"Lepard Pipeline params: {n_params:.2f}M (random init) | "
        f"loss=MatchMotionLoss(match_type={lepard_cfg['train_loss']['match_type']}, "
        f"motion_weight={lepard_cfg['train_loss']['motion_weight']}, "
        f"coarse_match_radius={lepard_cfg.kpfcn_config.coarse_match_radius}m) | lr={args.lr}",
        flush=True,
    )

    # Calibrated KPConv neighborhood limits for our 1/2/4/8 mm liver grids
    neighborhood_limits = [38, 36, 36, 38]
    optimizer = torch.optim.AdamW(posenet.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.rigid_epochs)

    # Precompute deformed dense surface per deformation for exact deformed coarse correspondences
    def_dense_z: Dict[int, np.ndarray] = {}
    for rec in samples:
        dk = rec["def_k"]
        if dk not in def_dense_z:
            c = cases[rec["case"]]
            d = defs[dk]
            tri = c["triangles"][c["dense_tri_id"]]
            b = c["dense_bary"].astype(np.float32)
            zv = d["z_vertices"].astype(np.float32)
            def_dense_z[dk] = b[:, 0:1] * zv[tri[:, 0]] + b[:, 1:2] * zv[tri[:, 1]] + b[:, 2:3] * zv[tri[:, 2]]

    best_val_pose = float("inf")
    best_state = None
    t0 = time.time()

    for ep in range(1, args.rigid_epochs + 1):
        posenet.train()
        rng = np.random.default_rng(args.seed * 1000 + ep)
        order = rng.permutation(len(train_samples))
        tr_loss_sum, tr_rec_sum, tr_prec_sum, tr_pose_sum, n_batches = 0.0, 0.0, 0.0, 0.0, 0

        for start in range(0, len(order), args.batch_size):
            batch_recs = [train_samples[int(i)] for i in order[start : start + args.batch_size]]
            src_list, tgt_list, rot_list, trn_list, def_list = [], [], [], [], []
            for rec in batch_recs:
                c = cases[rec["case"]]
                x_all = c["dense_points"].astype(np.float32)
                z_all = def_dense_z[rec["def_k"]]
                if args.mode == "overfit":
                    rng_det = np.random.default_rng(rec["index"])
                    sel = rng_det.choice(len(x_all), size=min(args.n_pts, len(x_all)), replace=False)
                    x_in = x_all[sel].copy()
                    z_s = z_all[sel].copy()
                    R_gt = rec["R_true"].astype(np.float64).copy()
                    t_gt = rec["t_true"].astype(np.float64).copy()
                    c_raw = sample_fixed_points(rec["cloud_clean"], args.n_pts, rng_det)
                    c_corr = (c_raw / max(rec["sigma_true"], 1e-6)).astype(np.float32)
                else:
                    sel = rng.choice(len(x_all), size=min(args.n_pts, len(x_all)), replace=False)
                    x_s = x_all[sel].copy()
                    z_s = z_all[sel].copy()
                    R_gt = rec["R_true"].astype(np.float64).copy()
                    t_gt = rec["t_true"].astype(np.float64).copy()

                    # Preop-side rotation Q + +-1 mm jitter (MODEL_IO §6, NO scale aug)
                    euler = np.clip(rng.normal(0.0, 0.06, size=3), -0.18, 0.18)
                    Q = Rotation.from_euler("zyx", euler).as_matrix()
                    x_s = (x_s @ Q.T).astype(np.float32)
                    z_s = (z_s @ Q.T).astype(np.float32)
                    R_gt = R_gt @ Q.T
                    x_in = x_s + ((rng.random(x_s.shape) - 0.5) * 0.002).astype(np.float32)

                    # Use sigma_true during Stage 1B training so GT correspondences are exact
                    c_raw = sample_fixed_points(rec["cloud_clean"], args.n_pts, rng)
                    c_raw = c_raw + ((rng.random(c_raw.shape) - 0.5) * 0.002).astype(np.float32)
                    c_corr = (c_raw / max(rec["sigma_true"], 1e-6)).astype(np.float32)

                src_list.append(x_in)
                tgt_list.append(c_corr)
                rot_list.append(R_gt.astype(np.float32))
                trn_list.append(t_gt.astype(np.float32))
                def_list.append(z_s)

            batch = build_kpconv_batch(src_list, tgt_list, lepard_cfg.kpfcn_config, neighborhood_limits,
                                       rot_list=rot_list, trn_list=trn_list, src_deformed_list=def_list)
            batch = move_batch_to_device(batch, device)
            pred = posenet(batch)
            losses = compute_match_loss_and_metrics(pred, criterion)

            optimizer.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(posenet.parameters(), 5.0)
            optimizer.step()

            tr_loss_sum += float(losses["total"].item())
            tr_rec_sum += float(losses["recall"].item()) if torch.isfinite(losses["recall"]) else 0.0
            tr_prec_sum += float(losses["precision"].item()) if torch.isfinite(losses["precision"]) else 0.0
            tr_pose_sum += float(losses["pose_mm"].item())
            n_batches += 1
        scheduler.step()

        log_every = max(1, args.rigid_epochs // 10)
        if ep == 1 or ep % log_every == 0 or ep == args.rigid_epochs:
            _, va_oracle = evaluate_stage1_on_records(
                val_samples, cases, None, posenet, lepard_cfg,
                neighborhood_limits, args.n_pts, device, use_true_sigma=True,
            )
            if args.mode == "overfit":
                if va_oracle["pose_pt_mm"] < best_val_pose:
                    best_val_pose = va_oracle["pose_pt_mm"]
                    best_state = {k: v.detach().cpu().clone() for k, v in posenet.state_dict().items()}
                print(
                    f"ep {ep:3d}/{args.rigid_epochs} ({time.time() - t0:5.1f}s) | "
                    f"focal={tr_loss_sum/n_batches:5.3f} rec={tr_rec_sum/n_batches:5.3f} prec={tr_prec_sum/n_batches:5.3f} tr_pose={tr_pose_sum/n_batches:5.1f}mm | "
                    f"eval(16) RRE={va_oracle['rre_deg']:5.1f}deg RTE={va_oracle['rte_mm']:5.1f}mm pose={va_oracle['pose_pt_mm']:5.1f}mm",
                    flush=True,
                )
            else:
                _, va_m = evaluate_stage1_on_records(
                    val_samples, cases, scale_head, posenet, lepard_cfg,
                    neighborhood_limits, args.n_pts, device, use_true_sigma=False,
                )
                if va_m["pose_pt_mm"] < best_val_pose:
                    best_val_pose = va_m["pose_pt_mm"]
                    best_state = {k: v.detach().cpu().clone() for k, v in posenet.state_dict().items()}
                    torch.save(best_state, args.out / "lepard_posenet.pt")
                print(
                    f"ep {ep:3d}/{args.rigid_epochs} ({time.time() - t0:5.1f}s) | "
                    f"focal={tr_loss_sum/n_batches:5.3f} rec={tr_rec_sum/n_batches:5.3f} prec={tr_prec_sum/n_batches:5.3f} tr_pose={tr_pose_sum/n_batches:5.1f}mm | "
                    f"val(sigma_hat) RRE={va_m['rre_deg']:5.1f}deg (med {va_m['rre_med_deg']:4.1f}) RTE={va_m['rte_mm']:5.1f}mm (med {va_m['rte_med_mm']:4.1f}) pose={va_m['pose_pt_mm']:5.1f}mm | "
                    f"val(oracle_s) RRE={va_oracle['rre_deg']:5.1f}deg pose={va_oracle['pose_pt_mm']:5.1f}mm",
                    flush=True,
                )

    if best_state is not None:
        posenet.load_state_dict(best_state)
    torch.save(posenet.state_dict(), args.out / "lepard_posenet.pt")

    if args.mode == "overfit":
        _, final_m = evaluate_stage1_on_records(
            train_samples, cases, None, posenet, lepard_cfg,
            neighborhood_limits, args.n_pts, device, use_true_sigma=True,
        )
        summary = {"mode": "overfit", "overfit_n": len(train_samples), "best_eval": final_m}
        (args.out / "stage1_overfit_summary.json").write_text(json.dumps(summary, indent=2))
        print("\nSTAGE 1B OVERFIT SUMMARY:", json.dumps(summary, indent=2), flush=True)
        return

    # --- 1C. Cache Stage 1 predictions for pilot100 and P2I-LReg ---
    print("\n=== Stage 1C: Caching frozen predictions ===", flush=True)
    all_preds, all_m = evaluate_stage1_on_records(samples, cases, scale_head, posenet, lepard_cfg,
                                                  neighborhood_limits, args.n_pts, device)
    _, tr_m = evaluate_stage1_on_records(train_samples, cases, scale_head, posenet, lepard_cfg,
                                         neighborhood_limits, args.n_pts, device)
    _, va_m = evaluate_stage1_on_records(val_samples, cases, scale_head, posenet, lepard_cfg,
                                         neighborhood_limits, args.n_pts, device)
    _, va_oracle_final = evaluate_stage1_on_records(val_samples, cases, None, posenet, lepard_cfg,
                                                    neighborhood_limits, args.n_pts, device, use_true_sigma=True)
    idxs = sorted(all_preds.keys())
    np.savez_compressed(
        args.out / "stage1_synth_preds.npz",
        indices=np.array(idxs, dtype=np.int32),
        sigma_hat=np.array([all_preds[i]["sigma_hat"] for i in idxs], dtype=np.float64),
        R_hat=np.stack([all_preds[i]["R_hat"] for i in idxs], axis=0),
        t_hat=np.stack([all_preds[i]["t_hat"] for i in idxs], axis=0),
    )
    print(f"Cached {len(idxs)} synthetic predictions -> {args.out / 'stage1_synth_preds.npz'}", flush=True)

    n_real = 0
    if args.real is not None and args.real.exists():
        n_real = cache_stage1_on_p2ilreg(args.real, scale_head, posenet, lepard_cfg, neighborhood_limits,
                                         args.n_pts, device, args.out / "stage1_p2ilreg_preds.npz")
        print(f"Cached {n_real} real P2I-LReg predictions -> {args.out / 'stage1_p2ilreg_preds.npz'}", flush=True)

    summary = {
        "scale_scalars_only": scalar_metrics,
        "scale_full": scale_metrics,
        "stage1_train": tr_m,
        "stage1_val": va_m,
        "stage1_val_oracle_sigma": va_oracle_final,
        "stage1_all": all_m,
        "n_cached_synth": len(idxs),
        "n_cached_real": n_real,
        "train_cases": sorted(train_case_set),
        "val_cases": sorted(val_case_set),
    }
    (args.out / "stage1_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSTAGE 1 SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
