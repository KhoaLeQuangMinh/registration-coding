"""Unified zero-shot P2I-LReg evaluation connecting cached Stage 1 poses -> Stage 2 deformation decoder
(MODEL_PLAN.md §7, runs cleanly in modern PyTorch 2.x `reg` environment).

Evaluates two rows on the exact same Stage 1 rigid predictions:
  1. Rigid only (d_hat = 0):          registered = R_hat @ x + t_hat
  2. Ours (Stage 1 + Stage 2 decoder): registered = R_hat @ (x + d_hat) + t_hat

Reports both papers' metrics:
  - dice_p2i (%)      Self-P2IR rendering convention (calibrated K, smooth=1, p=2)
  - dice_centred (%)  Geometrically consistent silhouette with image-centre principal point K_c
  - cd_view_mm (mm)   One-way Chamfer distance: cloud_corrected -> registered (Vis2Reg L3D)
  - cd_p2i            Self-P2IR metric: 1000 * mean(d1^2 + d2^2) in m^2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from scipy.spatial import cKDTree

from model.data.cleaning import clean_cloud, farthest_point_sample_np
from model.nets.pivots_decoder import PivotsSurfaceDecoder


def read_obj_mesh(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with path.open("r") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append([float(p[1]), float(p[2]), float(p[3])])
            elif line.startswith("f "):
                p = line.split()[1:]
                idx = [int(tok.split("/")[0]) - 1 for tok in p]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def read_ply_xyz(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        fmt, n_verts, props, in_v = "ascii", 0, [], False
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element vertex "):
                n_verts = int(line.split()[2])
                in_v = True
            elif line.startswith("element "):
                in_v = False
            elif in_v and line.startswith("property "):
                parts = line.split()
                props.append((parts[1], parts[2]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            return np.loadtxt(f, max_rows=n_verts)[:, :3].astype(np.float64)
        tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
                "uchar": "u1", "uint8": "u1", "int": "<i4", "int32": "<i4"}
        dt = np.dtype([(name, tmap[t]) for t, name in props])
        arr = np.fromfile(f, dtype=dt, count=n_verts)
        return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def render_silhouette_union(verts_cam: np.ndarray, faces: np.ndarray, K: np.ndarray, h: int, w: int) -> np.ndarray:
    """Exact silhouette union (draws triangles individually so front/back overlaps never XOR-cancel)."""
    z = verts_cam[:, 2]
    ok = (z[faces] > 1e-4).all(axis=1)
    faces = faces[ok]
    uv = np.stack([K[0, 0] * verts_cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2],
                   K[1, 1] * verts_cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]], axis=1)
    img = np.zeros((h, w), dtype=np.uint8)
    tris = np.round(uv[faces]).astype(np.int32)
    for tri in tris:
        cv2.fillConvexPoly(img, tri, 1, lineType=cv2.LINE_8)
    return img.astype(bool)


def dice_p2i_pct(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(np.float64).ravel(), gt.astype(np.float64).ravel()
    return float((2.0 * (p * g).sum() + 1.0) / ((p * p).sum() + (g * g).sum() + 1.0) * 100.0)


def score_prediction(verts_cam: np.ndarray, faces: np.ndarray, cloud_corr: np.ndarray,
                     mask: np.ndarray, K: np.ndarray) -> Dict[str, float]:
    h, w = mask.shape
    K_c = K.copy()
    K_c[0, 2], K_c[1, 2] = w / 2.0, h / 2.0
    sil_cal = render_silhouette_union(verts_cam, faces, K, h, w)
    sil_cen = render_silhouette_union(verts_cam, faces, K_c, h, w)

    # 3D Chamfer metrics
    t_mod = cKDTree(verts_cam)
    t_obs = cKDTree(cloud_corr)
    d_o2m = t_mod.query(cloud_corr)[0]
    d_m2o = t_obs.query(verts_cam)[0]
    return {
        "dice_p2i": dice_p2i_pct(sil_cal, mask),
        "dice_centred": dice_p2i_pct(sil_cen, mask),
        "cd_view_mm": float(d_o2m.mean() * 1000.0),
        "cd_sym_mm": float(0.5 * (d_o2m.mean() + d_m2o.mean()) * 1000.0),
        "cd_p2i": float(1000.0 * (float((d_o2m ** 2).mean()) + float((d_m2o ** 2).mean()))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--stage1-preds", type=Path, required=True)
    ap.add_argument("--stage2-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("test", "all"), default="test")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    # Load Stage 1 cached predictions
    s1 = np.load(args.stage1_preds, allow_pickle=False)
    s1_map = {
        str(k): (float(sig), R.astype(np.float64), t.astype(np.float64))
        for k, sig, R, t in zip(s1["keys"], s1["sigma_hat"], s1["R_hat"], s1["t_hat"])
    }

    # Load Stage 2 decoder
    ckpt = torch.load(args.stage2_ckpt, map_location=device, weights_only=False)
    decoder = PivotsSurfaceDecoder().to(device)
    decoder.load_state_dict(ckpt["model_state_dict"])
    decoder.eval()

    rng = np.random.default_rng(0)
    rigid_rows, ours_rows = [], []

    with torch.no_grad():
        for pdir in sorted(args.real.iterdir()):
            if not pdir.is_dir() or not pdir.name.isdigit():
                continue
            mesh_path = pdir / "model" / "reconstructed_mesh_world_m.obj"
            if not mesh_path.exists():
                continue
            verts_raw, faces = read_obj_mesh(mesh_path)
            ct_origin = verts_raw.mean(0)
            verts_ct = verts_raw - ct_origin
            vnorms = vertex_normals(verts_ct, faces)

            # Subsample 2,500 preop points for Stage 2 decoder
            idx_2500 = rng.choice(len(verts_ct), size=min(2500, len(verts_ct)), replace=False)
            x_2500 = verts_ct[idx_2500]
            n_2500 = vnorms[idx_2500]
            p_xyz_t = torch.from_numpy(x_2500.astype(np.float32)).unsqueeze(0).to(device)
            p_nrm_t = torch.from_numpy(n_2500.astype(np.float32)).unsqueeze(0).to(device)
            all_xyz_t = torch.from_numpy(verts_ct.astype(np.float32)).unsqueeze(0).to(device)

            K = np.array(yaml.safe_load(open(pdir / "real/CAM_K.yml"))["00000"][0]["cam_K"], float).reshape(3, 3)
            splits = ("test_real",) if args.split == "test" else ("test_real", "train_real")
            frames = []
            for sp in splits:
                f = pdir / f"{sp}.txt"
                if f.exists():
                    frames.extend(line.strip() for line in f.read_text().splitlines() if line.strip())

            for name in frames:
                key = f"{pdir.name}/{name}"
                if key not in s1_map:
                    continue
                sigma_hat, R_hat, t_hat = s1_map[key]
                lbl = np.asarray(Image.open(pdir / f"real/labels/{name}/label.png"))
                mask = (lbl[..., 0] > 0) if lbl.ndim == 3 else (lbl > 0)
                pts_m = read_ply_xyz(pdir / f"real/liverPcds/{name}.ply") / 1000.0
                sub = pts_m[::8]
                vals, counts = np.unique(np.round(sub, 5), axis=0, return_counts=True)
                lens = vals[int(np.argmax(counts))]
                liver_pts = sub[np.linalg.norm(sub - lens[None, :], axis=1) > 1e-4] - lens[None, :]
                if len(liver_pts) < 50:
                    continue
                if np.median(liver_pts[:, 2]) < 0:
                    liver_pts = -liver_pts

                cloud_clean = clean_cloud(liver_pts, k=20, std_ratio=2.0)
                cloud_corr = cloud_clean / max(sigma_hat, 1e-6)
                q_all = (cloud_corr - t_hat[None, :]) @ R_hat
                _, q_1024 = farthest_point_sample_np(q_all, 1024, anchor_origin=True)
                q_t = torch.from_numpy(q_1024.astype(np.float32)).unsqueeze(0).to(device)

                # 1. Rigid only
                verts_rigid_cam = verts_ct @ R_hat.T + t_hat[None, :]
                r_score = score_prediction(verts_rigid_cam, faces, cloud_corr, mask, K)
                rigid_rows.append({"key": key, **r_score})

                # 2. Ours: Stage 1 + Stage 2 decoder -> IDW interpolate 2500 -> full mesh
                d_2500 = decoder(p_xyz_t, p_nrm_t, q_t)["pred_disp"]
                d_full = PivotsSurfaceDecoder.interpolate_to_points(p_xyz_t, d_2500, all_xyz_t, k=4)[0].cpu().numpy()
                verts_def_cam = (verts_ct + d_full) @ R_hat.T + t_hat[None, :]
                o_score = score_prediction(verts_def_cam, faces, cloud_corr, mask, K)
                ours_rows.append({"key": key, "mean_disp_mm": float(np.linalg.norm(d_full, axis=1).mean() * 1000.0), **o_score})

    def _agg(rows: List[Dict]) -> Dict[str, str]:
        out = {}
        for k in ("dice_p2i", "dice_centred", "cd_view_mm", "cd_sym_mm", "cd_p2i"):
            a = np.array([r[k] for r in rows], float)
            out[k] = f"{a.mean():.2f} ± {a.std():.2f}" if len(a) else "n/a"
        return out

    summary = {
        "n_frames": len(ours_rows),
        "split": args.split,
        "rigid_only": _agg(rigid_rows),
        "stage1_plus_stage2": _agg(ours_rows),
    }
    (args.out / "p2ilreg_eval.json").write_text(json.dumps(summary, indent=2))
    md = [
        f"# Zero-Shot P2I-LReg End-to-End Evaluation ({len(ours_rows)} frames, split={args.split})",
        "",
        "| Method | Dice Self-P2IR (%) | Dice Centred (%) | CD Vis2Reg (mm) | CD Sym (mm) | CD Self-P2IR (m²×1000) |",
        "|---|---|---|---|---|---|",
        f"| Stage 1 Rigid only (`d̂ = 0`) | {summary['rigid_only']['dice_p2i']} | {summary['rigid_only']['dice_centred']} | {summary['rigid_only']['cd_view_mm']} | {summary['rigid_only']['cd_sym_mm']} | {summary['rigid_only']['cd_p2i']} |",
        f"| **Stage 1 + Stage 2 (Ours)** | {summary['stage1_plus_stage2']['dice_p2i']} | {summary['stage1_plus_stage2']['dice_centred']} | {summary['stage1_plus_stage2']['cd_view_mm']} | {summary['stage1_plus_stage2']['cd_sym_mm']} | {summary['stage1_plus_stage2']['cd_p2i']} |",
    ]
    report = "\n".join(md) + "\n"
    (args.out / "p2ilreg_eval_report.md").write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
