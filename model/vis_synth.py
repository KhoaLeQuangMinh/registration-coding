"""Generate qualitative 3D ground-truth comparison panels on synthetic compact data:
  1. End-to-end Stage 1 (v2) + Stage 2 on seen train vs unseen validation patients.
  2. Stage 2 deformation decoder alone on unseen validation patients under realistic (5 deg, 5 mm, 5%) pose/scale noise.

Every panel shows exact 3D vertex-to-vertex ground-truth errors (visible & hidden), RRE, RTE,
and 2D/3D overlays directly against the true deformed liver.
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

from model.data.compact_dataset import CompactDeformDataset, PoseScaleNoise, split_cases
from model.eval_p2ilreg import render_silhouette_union
from model.nets.pivots_decoder import PivotsSurfaceDecoder


def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    tr = float(np.trace(R_pred.T @ R_gt))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))


def load_stage1_cache(npz_path: Path) -> Dict[int, Dict[str, Any]]:
    d = np.load(npz_path, allow_pickle=False)
    out: Dict[int, Dict[str, Any]] = {}
    for idx, sig, R, t in zip(d["indices"], d["sigma_hat"], d["R_hat"], d["t_hat"]):
        out[int(idx)] = {
            "sigma_hat": float(sig),
            "R_hat": R.astype(np.float64),
            "t_hat": t.astype(np.float64),
        }
    return out


def render_2d_comparison(
    verts_gt: np.ndarray,
    verts_s1: np.ndarray,
    verts_s2: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray:
    """Clean 2D camera projection comparing GT deformed (green), Stage 1 rigid (cyan), Stage 1+2 (orange)."""
    # Render at 1/2 res for fast crisp drawing
    sw, sh = min(640, w), int(round(h * min(640, w) / float(w)))
    sx, sy = sw / float(w), sh / float(h)
    Ks = K.copy()
    Ks[0, 0] *= sx; Ks[0, 2] *= sx
    Ks[1, 1] *= sy; Ks[1, 2] *= sy

    sil_gt = render_silhouette_union(verts_gt, faces, Ks, sh, sw)
    sil_s1 = render_silhouette_union(verts_s1, faces, Ks, sh, sw)
    sil_s2 = render_silhouette_union(verts_s2, faces, Ks, sh, sw)

    canvas = np.full((sh, sw, 3), 24, dtype=np.uint8)
    # Soft fill: GT light green, Stage 1 cyan tint, Stage 1+2 orange tint
    canvas[sil_gt] = (35, 95, 45)
    canvas[sil_s1] = np.clip(canvas[sil_s1].astype(np.float32) * 0.55 + np.array([0, 180, 220]) * 0.45, 0, 255).astype(np.uint8)
    canvas[sil_s2] = np.clip(canvas[sil_s2].astype(np.float32) * 0.55 + np.array([255, 130, 30]) * 0.45, 0, 255).astype(np.uint8)

    for sil, col, th in [
        (sil_s1, (0, 220, 255), 2),
        (sil_s2, (255, 140, 30), 2),
        (sil_gt, (60, 255, 90), 3),
    ]:
        cnts, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, col, thickness=th)
    return canvas


def run_eval_subset(
    ds: CompactDeformDataset,
    decoder: PivotsSurfaceDecoder,
    device: torch.device,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            p_xyz = item["preop_xyz"].unsqueeze(0).to(device)
            p_nrm = item["preop_normals"].unsqueeze(0).to(device)
            q_xyz = item["cloud_ct"].unsqueeze(0).to(device)
            d_pred = decoder(p_xyz, p_nrm, q_xyz)["pred_disp"][0].cpu().numpy().astype(np.float64)

            x = item["preop_xyz"].numpy().astype(np.float64)
            y_gt = item["y_cam_true"].numpy().astype(np.float64)
            vis = item["visible"].numpy().astype(bool)
            R_hat = item["R_hat"].numpy().astype(np.float64)
            t_hat = item["t_hat"].numpy().astype(np.float64)
            R_true = item["R_true"].numpy().astype(np.float64)
            t_true = item["t_true"].numpy().astype(np.float64)
            sig_hat = float(item["sigma_hat"])
            sig_true = float(item["sigma_true"])
            cloud_corr = item["cloud_cam"].numpy().astype(np.float64) / max(sig_hat, 1e-6)

            y_rigid = x @ R_hat.T + t_hat[None, :]
            y_def = (x + d_pred) @ R_hat.T + t_hat[None, :]

            err_r = np.linalg.norm(y_rigid - y_gt, axis=1) * 1000.0
            err_d = np.linalg.norm(y_def - y_gt, axis=1) * 1000.0
            disp_pred = np.linalg.norm(d_pred, axis=1) * 1000.0
            disp_true = np.linalg.norm(item["d_shape_true"].numpy(), axis=1) * 1000.0

            # Load full mesh + camera K for 2D projection
            sample_idx = int(item["index"])
            case = str(item["case"])
            c_dict = ds._get_case(case)
            with np.load(ds.samples[i], allow_pickle=False) as s_npz:
                K = s_npz["K"].astype(np.float64)
                mask = s_npz["mask"].astype(bool)
                def_k = int(s_npz["deformation_k"])
            d_dict = ds._get_def(def_k)
            h, w = mask.shape
            K_c = K.copy()
            K_c[0, 2], K_c[1, 2] = w / 2.0, h / 2.0

            verts_ct = c_dict["vertices"].astype(np.float64)
            faces = c_dict["triangles"].astype(np.int32)
            z_verts = d_dict["z_vertices"].astype(np.float64)
            all_xyz_t = torch.from_numpy(verts_ct.astype(np.float32)).unsqueeze(0).to(device)
            d_full = PivotsSurfaceDecoder.interpolate_to_points(
                p_xyz, torch.from_numpy(d_pred.astype(np.float32)).unsqueeze(0).to(device), all_xyz_t, k=4
            )[0].cpu().numpy().astype(np.float64)

            verts_gt = z_verts @ R_true.T + t_true[None, :]
            verts_s1 = verts_ct @ R_hat.T + t_hat[None, :]
            verts_s2 = (verts_ct + d_full) @ R_hat.T + t_hat[None, :]

            rows.append(
                {
                    "index": sample_idx,
                    "case": case,
                    "rre_deg": rotation_error_deg(R_hat, R_true),
                    "rte_mm": float(np.linalg.norm(t_hat - t_true) * 1000.0),
                    "sigma_hat": sig_hat,
                    "sigma_true": sig_true,
                    "err_r_pts": err_r,
                    "err_d_pts": err_d,
                    "err_r_all": float(err_r.mean()),
                    "err_r_vis": float(err_r[vis].mean()) if vis.any() else float(err_r.mean()),
                    "err_r_hid": float(err_r[~vis].mean()) if (~vis).any() else float(err_r.mean()),
                    "err_d_all": float(err_d.mean()),
                    "err_d_vis": float(err_d[vis].mean()) if vis.any() else float(err_d.mean()),
                    "err_d_hid": float(err_d[~vis].mean()) if (~vis).any() else float(err_d.mean()),
                    "disp_pred_mean": float(disp_pred.mean()),
                    "disp_true_mean": float(disp_true.mean()),
                    "y_gt": y_gt * 1000.0,
                    "y_rigid": y_rigid * 1000.0,
                    "y_def": y_def * 1000.0,
                    "cloud_corr": cloud_corr * 1000.0,
                    "verts_gt": verts_gt,
                    "verts_s1": verts_s1,
                    "verts_s2": verts_s2,
                    "faces": faces,
                    "K_c": K_c,
                    "hw": (h, w),
                }
            )
    return rows


def plot_e2e_panel(train_rows: List[Dict[str, Any]], val_rows: List[Dict[str, Any]], out_path: Path) -> None:
    tr_s = sorted(train_rows, key=lambda r: r["err_d_all"])
    va_s = sorted(val_rows, key=lambda r: r["err_d_all"])

    picked: List[Tuple[str, Dict[str, Any]]] = []
    # 2 seen training samples (1 best, 1 median)
    picked.append(("TRAIN (best)", tr_s[len(tr_s) // 8]))
    picked.append(("TRAIN (med)", tr_s[len(tr_s) // 2]))
    # 4 unseen validation samples (best, 2 median from both val cases, worst)
    picked.append(("UNSEEN VAL (best)", va_s[0]))
    picked.append(("UNSEEN VAL (p35)", va_s[len(va_s) // 3]))
    picked.append(("UNSEEN VAL (p65)", va_s[(2 * len(va_s)) // 3]))
    picked.append(("UNSEEN VAL (worst)", va_s[-1]))

    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, 4, figsize=(21, 3.8 * n_rows), dpi=150)
    col_titles = [
        "2D Camera View (Green=GT, Cyan=S1, Orange=S1+S2)",
        "3D Front View X–Y (mm, Exact GT vs Pred)",
        "3D Top-Down Depth X–Z (mm, Exact GT vs Pred)",
        "3D Per-Vertex Error of S1+S2 vs Exact GT (mm)",
    ]
    for c_i, t in enumerate(col_titles):
        axes[0, c_i].set_title(t, fontsize=11.5, fontweight="bold", pad=9)

    for r_i, (tag, rec) in enumerate(picked):
        h, w = rec["hw"]
        img2d = render_2d_comparison(rec["verts_gt"], rec["verts_s1"], rec["verts_s2"], rec["faces"], rec["K_c"], h, w)
        axes[r_i, 0].imshow(img2d)
        axes[r_i, 0].set_ylabel(
            f"{tag}\nidx={rec['index']} ({rec['case']})\n"
            f"RRE={rec['rre_deg']:.1f}°  RTE={rec['rte_mm']:.0f}mm\n"
            f"σ̂={rec['sigma_hat']:.2f} (GT {rec['sigma_true']:.2f})",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[r_i, 0].set_xticks([]); axes[r_i, 0].set_yticks([])

        yg, yr, yd, cc = rec["y_gt"], rec["y_rigid"], rec["y_def"], rec["cloud_corr"]
        # Col 2: Front X-Y (invert Y so image-down matches)
        ax1 = axes[r_i, 1]
        ax1.scatter(yg[:, 0], yg[:, 1], s=3.0, c="#2dc653", alpha=0.45, label="Exact GT deformed")
        ax1.scatter(yr[:, 0], yr[:, 1], s=2.2, c="#00b4d8", alpha=0.28, label="Stage 1 rigid")
        ax1.scatter(yd[:, 0], yd[:, 1], s=2.5, c="#ff7b00", alpha=0.40, label="Stage 1+2 deform")
        ax1.scatter(cc[::3, 0], cc[::3, 1], s=3.0, c="black", alpha=0.55, label="Obs cloud / σ̂")
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.invert_yaxis()
        ax1.set_xlabel(f"Rigid: {rec['err_r_all']:.1f}mm (vis {rec['err_r_vis']:.1f} / hid {rec['err_r_hid']:.1f})", fontsize=9.5, fontweight="bold")
        ax1.grid(True, alpha=0.25)
        if r_i == 0:
            ax1.legend(loc="upper right", fontsize=7.5, markerscale=2.2, framealpha=0.9)

        # Col 3: Top-down X-Z
        ax2 = axes[r_i, 2]
        ax2.scatter(yg[:, 0], yg[:, 2], s=3.0, c="#2dc653", alpha=0.45)
        ax2.scatter(yr[:, 0], yr[:, 2], s=2.2, c="#00b4d8", alpha=0.28)
        ax2.scatter(yd[:, 0], yd[:, 2], s=2.5, c="#ff7b00", alpha=0.40)
        ax2.scatter(cc[::3, 0], cc[::3, 2], s=3.0, c="black", alpha=0.55)
        ax2.set_aspect("equal", adjustable="datalim")
        ax2.invert_yaxis()
        ax2.set_xlabel(f"S1+S2: {rec['err_d_all']:.1f}mm (vis {rec['err_d_vis']:.1f} / hid {rec['err_d_hid']:.1f})", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Depth Z (mm)", fontsize=8.5)
        ax2.grid(True, alpha=0.25)

        # Col 4: Per-vertex 3D error heatmap on GT liver shape (front X-Y)
        ax3 = axes[r_i, 3]
        vmax = 80.0 if rec["err_d_all"] > 25.0 else 30.0
        sc = ax3.scatter(yg[:, 0], yg[:, 1], s=5.0, c=rec["err_d_pts"], cmap="turbo", vmin=0.0, vmax=vmax)
        ax3.set_aspect("equal", adjustable="datalim")
        ax3.invert_yaxis()
        ax3.set_xlabel(f"3D Vertex Error (0–{int(vmax)} mm) | mean={rec['err_d_all']:.1f}mm", fontsize=9.5, fontweight="bold")
        ax3.grid(True, alpha=0.25)
        plt.colorbar(sc, ax=ax3, fraction=0.046, pad=0.03)

    fig.suptitle(
        "Synthetic Exact 3D Ground-Truth Check — End-to-End Stage 1 (v2) + Stage 2 (Trained on 8 Livers / 80 Views)\n"
        "Top 2 rows = Seen Training Patients (16°/27mm avg)   |   Bottom 4 rows = Unseen Validation Patients (52°/65mm avg)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved E2E synthetic panel -> {out_path}", flush=True)


def plot_stage2_noisy_panel(val_rows: List[Dict[str, Any]], out_path: Path) -> None:
    # Pick 4 diverse unseen val samples (2 from each val case, sorted by improvement)
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for r in val_rows:
        by_case.setdefault(r["case"], []).append(r)
    picked: List[Tuple[str, Dict[str, Any]]] = []
    for case in sorted(by_case.keys()):
        c_rows = sorted(by_case[case], key=lambda r: (r["err_r_all"] - r["err_d_all"]), reverse=True)
        picked.append((f"UNSEEN {case} (best)", c_rows[0]))
        picked.append((f"UNSEEN {case} (med)", c_rows[len(c_rows) // 2]))

    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, 4, figsize=(21, 3.9 * n_rows), dpi=150)
    col_titles = [
        "3D Front X–Y: Exact GT (green) vs Rigid (cyan) vs Stage 2 (orange)",
        "3D Top-Down X–Z: Exact GT (green) vs Rigid (cyan) vs Stage 2 (orange)",
        "3D Vertex Error BEFORE Stage 2 (Rigid only, 0–15 mm)",
        "3D Vertex Error AFTER Stage 2 (Rigid + Deform, 0–15 mm)",
    ]
    for c_i, t in enumerate(col_titles):
        axes[0, c_i].set_title(t, fontsize=11, fontweight="bold", pad=9)

    for r_i, (tag, rec) in enumerate(picked):
        yg, yr, yd, cc = rec["y_gt"], rec["y_rigid"], rec["y_def"], rec["cloud_corr"]

        ax0 = axes[r_i, 0]
        ax0.scatter(yg[:, 0], yg[:, 1], s=3.5, c="#2dc653", alpha=0.50, label="Exact GT deformed")
        ax0.scatter(yr[:, 0], yr[:, 1], s=2.2, c="#00b4d8", alpha=0.30, label="Noisy Rigid input")
        ax0.scatter(yd[:, 0], yd[:, 1], s=2.8, c="#ff7b00", alpha=0.45, label="Stage 2 deformed")
        ax0.scatter(cc[::3, 0], cc[::3, 1], s=3.0, c="black", alpha=0.60, label="Obs cloud / σ̂")
        ax0.set_aspect("equal", adjustable="datalim")
        ax0.invert_yaxis()
        ax0.set_ylabel(
            f"{tag}\nidx={rec['index']}\nRRE={rec['rre_deg']:.1f}° RTE={rec['rte_mm']:.1f}mm\n"
            f"GT |d|={rec['disp_true_mean']:.1f}mm",
            fontsize=9.5,
            fontweight="bold",
        )
        ax0.grid(True, alpha=0.25)
        if r_i == 0:
            ax0.legend(loc="upper right", fontsize=7.5, markerscale=2.2, framealpha=0.9)

        ax1 = axes[r_i, 1]
        ax1.scatter(yg[:, 0], yg[:, 2], s=3.5, c="#2dc653", alpha=0.50)
        ax1.scatter(yr[:, 0], yr[:, 2], s=2.2, c="#00b4d8", alpha=0.30)
        ax1.scatter(yd[:, 0], yd[:, 2], s=2.8, c="#ff7b00", alpha=0.45)
        ax1.scatter(cc[::3, 0], cc[::3, 2], s=3.0, c="black", alpha=0.60)
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.invert_yaxis()
        ax1.set_ylabel("Depth Z (mm)", fontsize=8.5)
        ax1.grid(True, alpha=0.25)

        vmax = 15.0
        ax2 = axes[r_i, 2]
        sc2 = ax2.scatter(yg[:, 0], yg[:, 1], s=5.5, c=rec["err_r_pts"], cmap="turbo", vmin=0.0, vmax=vmax)
        ax2.set_aspect("equal", adjustable="datalim")
        ax2.invert_yaxis()
        ax2.set_xlabel(f"BEFORE (Rigid): {rec['err_r_all']:.2f} mm (vis {rec['err_r_vis']:.2f} / hid {rec['err_r_hid']:.2f})", fontsize=9.5, fontweight="bold")
        ax2.grid(True, alpha=0.25)
        plt.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.03)

        ax3 = axes[r_i, 3]
        sc3 = ax3.scatter(yg[:, 0], yg[:, 1], s=5.5, c=rec["err_d_pts"], cmap="turbo", vmin=0.0, vmax=vmax)
        ax3.set_aspect("equal", adjustable="datalim")
        ax3.invert_yaxis()
        delta = rec["err_d_all"] - rec["err_r_all"]
        ax3.set_xlabel(f"AFTER (Stage 2): {rec['err_d_all']:.2f} mm ({delta:+.2f} mm | vis {rec['err_d_vis']:.2f} / hid {rec['err_d_hid']:.2f})", fontsize=9.5, fontweight="bold")
        ax3.grid(True, alpha=0.25)
        plt.colorbar(sc3, ax=ax3, fraction=0.046, pad=0.03)

    fig.suptitle(
        "Stage 2 Learned Deformation Decoder Isolated — Unseen Validation Livers Under Realistic (5°, 5 mm, 5%) Rigid Error\n"
        "Exact 3D vertex-to-vertex error before vs after Stage 2 (same 0–15 mm color scale; cooler blue = closer to exact 3D GT)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved Stage 2 isolated synthetic panel -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--stage1-preds", type=Path, required=True)
    ap.add_argument("--stage2-e2e-ckpt", type=Path, required=True)
    ap.add_argument("--stage2-noisy-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-cases", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_cases, val_cases = split_cases(args.data, val_count=args.val_cases, seed=args.seed)
    s1_cache = load_stage1_cache(args.stage1_preds)

    # Panel 1: End-to-end Stage 1 v2 + Stage 2
    dec_e2e = PivotsSurfaceDecoder().to(device)
    dec_e2e.load_state_dict(torch.load(args.stage2_e2e_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    dec_e2e.eval()

    ds_tr = CompactDeformDataset(args.data, cases=train_cases, augment=False, cached_stage1=s1_cache, seed=args.seed)
    ds_va = CompactDeformDataset(args.data, cases=val_cases, augment=False, cached_stage1=s1_cache, seed=args.seed)
    # Only need a subset of train (first 24) + all 20 val
    ds_tr.samples = ds_tr.samples[:24]
    tr_rows = run_eval_subset(ds_tr, dec_e2e, device)
    va_rows = run_eval_subset(ds_va, dec_e2e, device)
    plot_e2e_panel(tr_rows, va_rows, args.out_dir / "synth_e2e_stage1_vs_stage2.png")

    # Panel 2: Stage 2 isolated on realistic (5 deg, 5 mm, 5%) pose/scale noise on unseen val cases
    dec_noisy = PivotsSurfaceDecoder().to(device)
    dec_noisy.load_state_dict(torch.load(args.stage2_noisy_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    dec_noisy.eval()
    ds_va_noisy = CompactDeformDataset(
        args.data, cases=val_cases, augment=False, pose_noise=PoseScaleNoise(5.0, 5.0, 0.05), seed=args.seed
    )
    va_noisy_rows = run_eval_subset(ds_va_noisy, dec_noisy, device)
    plot_stage2_noisy_panel(va_noisy_rows, args.out_dir / "synth_stage2_noisygt_val.png")


if __name__ == "__main__":
    main()
