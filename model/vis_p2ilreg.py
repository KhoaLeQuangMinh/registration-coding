"""Generate qualitative 2D surgical overlay + 3D alignment panels on real P2I-LReg test frames,
comparing Stage 1 (Rigid only) vs Stage 1 + Stage 2 (Rigid + Learned Deformation).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

from model.data.cleaning import clean_cloud, farthest_point_sample_np
from model.eval_p2ilreg import (
    dice_p2i_pct,
    read_obj_mesh,
    read_ply_xyz,
    render_silhouette_union,
    score_prediction,
    vertex_normals,
)
from model.nets.pivots_decoder import PivotsSurfaceDecoder


def fast_dice_approx(verts_cam: np.ndarray, faces: np.ndarray, mask: np.ndarray, K: np.ndarray) -> float:
    """Fast 1/4-res Dice for ranking all 92 frames quickly (exact full-res is computed on selected frames)."""
    h, w = mask.shape
    sh, sw = max(64, h // 4), max(64, w // 4)
    sx, sy = sw / float(w), sh / float(h)
    Ks = K.copy()
    Ks[0, 0] *= sx; Ks[0, 2] *= sx
    Ks[1, 1] *= sy; Ks[1, 2] *= sy
    mask_s = cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    # Subsample faces if very dense only for ranking; exact full faces are used for picked frames
    f_sub = faces[:: max(1, len(faces) // 8000)]
    sil = render_silhouette_union(verts_cam, f_sub, Ks, sh, sw)
    return dice_p2i_pct(sil, mask_s)


def render_shaded_overlay(
    rgb: np.ndarray,
    verts_cam: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    base_color_rgb: Tuple[int, int, int],
    alpha: float = 0.52,
) -> Tuple[np.ndarray, np.ndarray]:
    """Painter's-algorithm Lambertian shaded mesh overlay onto real laparoscopic RGB."""
    h, w = rgb.shape[:2]
    z = verts_cam[:, 2]
    ok = (z[faces] > 1e-4).all(axis=1)
    f_ok = faces[ok]
    if len(f_ok) == 0:
        return rgb.copy(), np.zeros((h, w), dtype=bool)

    v0 = verts_cam[f_ok[:, 0]]
    v1 = verts_cam[f_ok[:, 1]]
    v2 = verts_cam[f_ok[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_norm, 1e-12)
    # Lambertian shading from camera headlight (+z / -z)
    shade = 0.35 + 0.65 * np.abs(fn[:, 2])

    uv = np.stack(
        [
            K[0, 0] * verts_cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2],
            K[1, 1] * verts_cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2],
        ],
        axis=1,
    )
    z_tri = z[f_ok].mean(axis=1)
    order = np.argsort(z_tri)[::-1]  # back-to-front

    # Downscale render buffer for fast crisp rendering if 4K/1080p, then keep full res up to 960px wide
    scale = min(1.0, 960.0 / float(w))
    rw, rh = int(round(w * scale)), int(round(h * scale))
    rgb_s = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb.copy()
    uv_s = uv * scale

    canvas = np.zeros((rh, rw, 3), dtype=np.uint8)
    mask_u8 = np.zeros((rh, rw), dtype=np.uint8)
    tris = np.round(uv_s[f_ok]).astype(np.int32)
    base = np.array(base_color_rgb, dtype=np.float32)

    for idx in order:
        col = tuple(int(c) for c in np.clip(base * shade[idx], 0, 255))
        tri = tris[idx]
        cv2.fillConvexPoly(canvas, tri, col, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask_u8, tri, 1, lineType=cv2.LINE_8)

    sil = mask_u8 > 0
    out = rgb_s.copy()
    out[sil] = np.clip((1.0 - alpha) * rgb_s[sil].astype(np.float32) + alpha * canvas[sil].astype(np.float32), 0, 255).astype(np.uint8)

    # Crisp outline of predicted silhouette
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, base_color_rgb, thickness=max(2, int(round(2.5 * rw / 960.0))))
    return out, sil


def draw_gt_contour(img: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int] = (50, 255, 80)) -> np.ndarray:
    h, w = img.shape[:2]
    m_s = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    out = img.copy()
    contours, _ = cv2.findContours(m_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, thickness=max(2, int(round(3.0 * w / 960.0))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--stage1-preds", type=Path, required=True)
    ap.add_argument("--stage2-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-rows", type=int, default=6, help="Total rows (2 best, 2 median, 2 worst)")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    s1 = np.load(args.stage1_preds, allow_pickle=False)
    s1_map = {
        str(k): (float(sig), R.astype(np.float64), t.astype(np.float64))
        for k, sig, R, t in zip(s1["keys"], s1["sigma_hat"], s1["R_hat"], s1["t_hat"])
    }

    ckpt = torch.load(args.stage2_ckpt, map_location=device, weights_only=False)
    decoder = PivotsSurfaceDecoder().to(device)
    decoder.load_state_dict(ckpt["model_state_dict"])
    decoder.eval()

    rng = np.random.default_rng(0)
    records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for pdir in sorted(args.real.iterdir()):
            if not pdir.is_dir() or not pdir.name.isdigit():
                continue
            mesh_path = pdir / "model" / "reconstructed_mesh_world_m.obj"
            test_txt = pdir / "test_real.txt"
            if not mesh_path.exists() or not test_txt.exists():
                continue
            verts_raw, faces = read_obj_mesh(mesh_path)
            verts_ct = verts_raw - verts_raw.mean(0)
            vnorms = vertex_normals(verts_ct, faces)

            idx_2500 = rng.choice(len(verts_ct), size=min(2500, len(verts_ct)), replace=False)
            p_xyz_t = torch.from_numpy(verts_ct[idx_2500].astype(np.float32)).unsqueeze(0).to(device)
            p_nrm_t = torch.from_numpy(vnorms[idx_2500].astype(np.float32)).unsqueeze(0).to(device)
            all_xyz_t = torch.from_numpy(verts_ct.astype(np.float32)).unsqueeze(0).to(device)

            K = np.array(yaml.safe_load(open(pdir / "real/CAM_K.yml"))["00000"][0]["cam_K"], float).reshape(3, 3)
            frames = [line.strip() for line in test_txt.read_text().splitlines() if line.strip()]
            for name in frames:
                key = f"{pdir.name}/{name}"
                if key not in s1_map:
                    continue
                img_path = pdir / f"real/labels/{name}/img.png"
                lbl_path = pdir / f"real/labels/{name}/label.png"
                if not img_path.exists() or not lbl_path.exists():
                    continue
                sigma_hat, R_hat, t_hat = s1_map[key]
                lbl = np.asarray(Image.open(lbl_path))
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

                verts_rigid = verts_ct @ R_hat.T + t_hat[None, :]
                r_approx = fast_dice_approx(verts_rigid, faces, mask, K)

                d_2500 = decoder(p_xyz_t, p_nrm_t, q_t)["pred_disp"]
                d_full = PivotsSurfaceDecoder.interpolate_to_points(p_xyz_t, d_2500, all_xyz_t, k=4)[0].cpu().numpy()
                verts_def = (verts_ct + d_full) @ R_hat.T + t_hat[None, :]
                o_approx = fast_dice_approx(verts_def, faces, mask, K)
                disp_mm = np.linalg.norm(d_full, axis=1) * 1000.0

                records.append(
                    {
                        "key": key,
                        "patient": pdir.name,
                        "img_path": img_path,
                        "mask": mask,
                        "K": K,
                        "faces": faces,
                        "verts_rigid": verts_rigid,
                        "verts_def": verts_def,
                        "cloud_corr": cloud_corr,
                        "r_approx": r_approx,
                        "o_approx": o_approx,
                        "disp_mean_mm": float(disp_mm.mean()),
                        "disp_max_mm": float(disp_mm.max()),
                        "sigma_hat": sigma_hat,
                    }
                )
            print(f"Scanned patient {pdir.name} (total frames={len(records)})", flush=True)

    # Pick diverse representative frames from distinct patients where possible: 2 strong, 2 median, 2 hard
    records_sorted = sorted(records, key=lambda r: r["o_approx"], reverse=True)
    n = len(records_sorted)
    picked: List[Tuple[str, Dict[str, Any]]] = []
    used_patients = set()

    def _pick_from(cands: List[Dict[str, Any]], tag: str, count: int) -> None:
        got = 0
        for r in cands:
            if r["patient"] not in used_patients:
                picked.append((tag, r))
                used_patients.add(r["patient"])
                got += 1
                if got >= count:
                    return
        for r in cands:
            if all(r["key"] != p[1]["key"] for p in picked):
                picked.append((tag, r))
                got += 1
                if got >= count:
                    return

    per_bucket = max(1, args.n_rows // 3)
    # 2 strong (top 15%, preferring frames where Stage 2 also improved Dice)
    top_cands = sorted(records_sorted[: max(12, n // 6)], key=lambda r: (r["o_approx"] - r["r_approx"]), reverse=True)
    _pick_from(top_cands, "Strong", per_bucket)
    # 2 typical / median
    mid_start = max(0, n // 2 - 8)
    _pick_from(records_sorted[mid_start : mid_start + 16], "Median", per_bucket)
    # 2 hard / challenging (bottom 15%)
    _pick_from(list(reversed(records_sorted[-max(12, n // 6) :])), "Hard", per_bucket)

    # Compute EXACT full-resolution Dice & CD metrics on the selected frames
    for _, rec in picked:
        rec["r_score"] = score_prediction(rec["verts_rigid"], rec["faces"], rec["cloud_corr"], rec["mask"], rec["K"])
        rec["o_score"] = score_prediction(rec["verts_def"], rec["faces"], rec["cloud_corr"], rec["mask"], rec["K"])

    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, 4, figsize=(21, 3.8 * n_rows), dpi=150)
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = [
        "Real Laparoscope + GT Mask (green)",
        "Stage 1: Rigid Only (cyan)",
        "Stage 1 + Stage 2: Rigid + Deform (orange)",
        "3D Camera-Frame Alignment (mm)",
    ]
    for c_i, title in enumerate(col_titles):
        axes[0, c_i].set_title(title, fontsize=13, fontweight="bold", pad=10)

    for r_i, (tag, rec) in enumerate(picked):
        rgb = np.asarray(Image.open(rec["img_path"]).convert("RGB"))
        # Resize RGB to max 960px wide for consistent visual thickness
        h, w = rgb.shape[:2]
        scale = min(1.0, 960.0 / float(w))
        rw, rh = int(round(w * scale)), int(round(h * scale))
        rgb_s = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb

        img_gt = draw_gt_contour(rgb_s, rec["mask"])
        img_s1, _ = render_shaded_overlay(rgb, rec["verts_rigid"], rec["faces"], rec["K"], (0, 210, 255), alpha=0.48)
        img_s1 = draw_gt_contour(img_s1, rec["mask"])
        img_s2, _ = render_shaded_overlay(rgb, rec["verts_def"], rec["faces"], rec["K"], (255, 130, 30), alpha=0.52)
        img_s2 = draw_gt_contour(img_s2, rec["mask"])

        rs, os_ = rec["r_score"], rec["o_score"]
        d_dice = os_["dice_p2i"] - rs["dice_p2i"]
        d_cd = os_["cd_view_mm"] - rs["cd_view_mm"]

        axes[r_i, 0].imshow(img_gt)
        axes[r_i, 0].set_ylabel(f"[{tag}]\n{rec['key']}\nσ̂={rec['sigma_hat']:.2f}", fontsize=10, fontweight="bold")
        axes[r_i, 0].set_xticks([])
        axes[r_i, 0].set_yticks([])

        axes[r_i, 1].imshow(img_s1)
        axes[r_i, 1].set_xlabel(f"Dice: {rs['dice_p2i']:.1f}%  |  CD: {rs['cd_view_mm']:.1f} mm", fontsize=10.5, fontweight="bold")
        axes[r_i, 1].set_xticks([])
        axes[r_i, 1].set_yticks([])

        axes[r_i, 2].imshow(img_s2)
        axes[r_i, 2].set_xlabel(
            f"Dice: {os_['dice_p2i']:.1f}% ({d_dice:+.1f}%)  |  CD: {os_['cd_view_mm']:.1f} mm ({d_cd:+.1f})  |  ‖d̂‖={rec['disp_mean_mm']:.1f}mm (max {rec['disp_max_mm']:.1f})",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[r_i, 2].set_xticks([])
        axes[r_i, 2].set_yticks([])

        # Column 4: Clean 2D top-down (X vs Z depth) view in camera frame (mm)
        ax3 = axes[r_i, 3]
        vr = rec["verts_rigid"] * 1000.0
        vd = rec["verts_def"] * 1000.0
        cc = rec["cloud_corr"] * 1000.0
        step_m = max(1, len(vr) // 1500)
        step_c = max(1, len(cc) // 1200)
        ax3.scatter(vr[::step_m, 0], vr[::step_m, 2], s=2.5, c="#00b4d8", alpha=0.30, label="Stage 1 rigid")
        ax3.scatter(vd[::step_m, 0], vd[::step_m, 2], s=2.5, c="#ff7b00", alpha=0.35, label="Stage 1+2 deform")
        ax3.scatter(cc[::step_c, 0], cc[::step_c, 2], s=4.0, c="#2dc653", alpha=0.80, label="Real cloud / σ̂")
        ax3.set_aspect("equal", adjustable="datalim")
        ax3.invert_yaxis()
        ax3.set_xlabel("X cam (mm)   [top-down X-Z view]", fontsize=9)
        ax3.set_ylabel("Depth Z (mm)", fontsize=9)
        ax3.grid(True, alpha=0.25)
        if r_i == 0:
            ax3.legend(loc="upper right", fontsize=8, markerscale=2.5, framealpha=0.85)

    fig.suptitle(
        "Zero-Shot Real P2I-LReg Predictions (Trained from Scratch on 8 Synthetic Livers / 80 Views — 0 Real Training Frames)\n"
        "Green outline = Surgeon GT Mask   |   Cyan = Stage 1 Rigid Only   |   Orange = Stage 1 + Stage 2 Learned Deformation",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Saved qualitative panel ({n_rows} frames) -> {args.out}", flush=True)
    for tag, rec in picked:
        rs, os_ = rec["r_score"], rec["o_score"]
        print(
            f"  [{tag:6s}] {rec['key']:28s} | S1 Dice={rs['dice_p2i']:5.1f}% CD={rs['cd_view_mm']:4.1f}mm -> "
            f"S1+S2 Dice={os_['dice_p2i']:5.1f}% CD={os_['cd_view_mm']:4.1f}mm | mean|d|={rec['disp_mean_mm']:.1f}mm max={rec['disp_max_mm']:.1f}mm",
            flush=True,
        )


if __name__ == "__main__":
    main()
