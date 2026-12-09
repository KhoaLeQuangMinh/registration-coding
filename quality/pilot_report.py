"""Pilot data quality & sim-to-real distribution check (PLAN_SYNTH_TO_REAL.md Phase 3 & 5).

Usage:
    python quality/pilot_report.py \
        --synth /data/khoalq/registration/data/synthetic/pilot100_compact \
        --real  /data/khoalq/registration/data/p2ilreg \
        --out   /data/khoalq/registration/runs/pilot100_quality
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage


def pca_range(pts: np.ndarray) -> float:
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return 0.0
    c = pts - pts.mean(0)
    _, v = np.linalg.eigh(c.T @ c)
    p = c @ v[:, -1]
    return float(p.max() - p.min())


def read_obj_vertices(path: Path) -> np.ndarray:
    verts = []
    with path.open("r") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, float)


def read_ply_xyz(path: Path) -> np.ndarray:
    """Fast minimal PLY reader (binary_little_endian or ascii) returning (N, 3) float64 xyz."""
    try:
        import open3d as o3d
        return np.asarray(o3d.io.read_point_cloud(str(path)).points, float)
    except Exception:
        pass
    with path.open("rb") as f:
        fmt = "ascii"
        n_verts = 0
        props = []
        in_vert = False
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element vertex "):
                n_verts = int(line.split()[2])
                in_vert = True
            elif line.startswith("element "):
                in_vert = False
            elif in_vert and line.startswith("property "):
                parts = line.split()
                props.append((parts[1], parts[2]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n_verts)
            return data[:, :3].astype(float)
        type_map = {
            "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
            "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
            "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
            "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
        }
        dt = np.dtype([(name, type_map[t]) for t, name in props])
        arr = np.fromfile(f, dtype=dt, count=n_verts)
        return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(float)


def render_mask_fast(verts_cam: np.ndarray, faces: np.ndarray, K: np.ndarray, h: int, w: int) -> np.ndarray:
    """Fast triangle silhouette rasteriser (uses cv2 if available, else PIL)."""
    z = verts_cam[:, 2]
    ok_f = (z[faces] > 1e-4).all(axis=1)
    faces = faces[ok_f]
    uv = np.stack([K[0, 0] * verts_cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2],
                   K[1, 1] * verts_cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]], axis=1)
    try:
        import cv2
        img = np.zeros((h, w), np.uint8)
        tris = np.round(uv[faces] * 16).astype(np.int32)
        cv2.fillPoly(img, list(tris), 1, lineType=cv2.LINE_8, shift=4)
        return img.astype(bool)
    except Exception:
        from PIL import ImageDraw
        im = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(im)
        for tri in uv[faces]:
            draw.polygon([(float(tri[0, 0]), float(tri[0, 1])),
                          (float(tri[1, 0]), float(tri[1, 1])),
                          (float(tri[2, 0]), float(tri[2, 1]))], fill=1)
        return np.asarray(im) > 0


def audit_synthetic(synth_dir: Path) -> tuple[list[dict], dict, list[dict]]:
    sample_paths = sorted((synth_dir / "samples").glob("*.npz"))
    cases_cache: dict[str, dict] = {}
    defs_cache: dict[int, dict] = {}
    rows = []
    visuals = []
    checks = {"total": len(sample_paths), "no_nan": 0, "ortho_R": 0, "under_1mb": 0,
              "corr_under_1mm": 0, "dice_ge_99": 0}

    for sp in sample_paths:
        s = np.load(sp, allow_pickle=False)
        case_name = str(s["case"])
        def_k = int(s["deformation_k"])
        if case_name not in cases_cache:
            c = np.load(synth_dir / "cases" / f"{case_name}.npz", allow_pickle=False)
            cases_cache[case_name] = {k: c[k] for k in c.files}
        if def_k not in defs_cache:
            d = np.load(synth_dir / "deformations" / f"{def_k:06d}.npz", allow_pickle=False)
            defs_cache[def_k] = {k: d[k] for k in d.files}
        c = cases_cache[case_name]
        d = defs_cache[def_k]

        cloud = s["cloud"].astype(np.float64)
        mask = s["mask"].astype(bool)
        mask_clean = s["mask_clean"].astype(bool)
        field = s["field"].astype(bool)
        K = s["K"].astype(np.float64)
        h, w = int(s["image_size"][0]), int(s["image_size"][1])
        R_true, t_true = s["R_true"].astype(np.float64), s["t_true"].astype(np.float64)
        sigma_true = float(s["sigma_true"])
        sigma_pca = float(s["sigma_pca"])
        size_kb = sp.stat().st_size / 1024.0

        # Integrity checks
        no_nan = bool(np.isfinite(cloud).all() and np.isfinite(R_true).all() and np.isfinite(t_true).all()
                      and np.isfinite(sigma_true))
        ortho = bool(np.allclose(R_true.T @ R_true, np.eye(3), atol=1e-5) and np.isclose(np.linalg.det(R_true), 1.0, atol=1e-5))
        under_1mb = size_kb < 1024.0

        # Exact deformed surface in camera frame
        reg_verts = (d["z_vertices"].astype(np.float64) @ R_true.T) + t_true[None, :]
        tris = c["triangles"]

        # Correspondence error on clean liver pixels
        py, px = s["px_y"].astype(int), s["px_x"].astype(int)
        ptri = s["px_tri"]
        pb = s["px_bary"].astype(np.float64)
        w0, w1 = pb[:, 0], pb[:, 1]
        w2 = 1.0 - w0 - w1
        ok_corr = ptri >= 0
        corr_p95_mm = float("nan")
        if ok_corr.any():
            tv = reg_verts[tris[ptri[ok_corr]]]
            pts_corr = w0[ok_corr, None] * tv[:, 0] + w1[ok_corr, None] * tv[:, 1] + w2[ok_corr, None] * tv[:, 2]
            z_true = s["depth_true"].astype(np.float64)[py[ok_corr], px[ok_corr]]
            rays = np.stack([(px[ok_corr] + 0.5 - K[0, 2]) / K[0, 0],
                             (py[ok_corr] + 0.5 - K[1, 2]) / K[1, 1],
                             np.ones(ok_corr.sum())], axis=1)
            pts_depth = rays * z_true[:, None]
            corr_p95_mm = float(np.percentile(np.linalg.norm(pts_corr - pts_depth, axis=1) * 1000.0, 95))

        # Silhouette check: rendered liver covers mask_clean (occluders may hide parts of liver, so check recall on mask_clean)
        rendered = render_mask_fast(reg_verts, tris, K, h, w) & field
        # Precision/recall: mask_clean is a subset of unoccluded rendered liver
        inter = int((rendered & mask_clean).sum())
        clean_cov = inter / max(int(mask_clean.sum()), 1)

        checks["no_nan"] += int(no_nan)
        checks["ortho_R"] += int(ortho)
        checks["under_1mb"] += int(under_1mb)
        checks["corr_under_1mm"] += int(np.isfinite(corr_p95_mm) and corr_p95_mm < 1.0)
        checks["dice_ge_99"] += int(clean_cov >= 0.99)

        # Distribution metrics (comparable to real P2I-LReg)
        valid_pts = cloud[cloud[:, 2] > 0]
        med_depth_mm = float(np.median(valid_pts[:, 2]) * 1000.0) if len(valid_pts) else float("nan")
        depth_span_mm = float((np.percentile(valid_pts[:, 2], 95) - np.percentile(valid_pts[:, 2], 5)) * 1000.0) if len(valid_pts) else float("nan")
        ct_range = float(c["ct_range"])
        patch_ratio = pca_range(valid_pts) / ct_range if len(valid_pts) > 2 and ct_range > 0 else float("nan")
        liver_share = float(mask.sum() / max(int(field.sum()), 1))
        pieces = int(ndimage.label(mask, structure=np.ones((3, 3)))[1])
        disp = np.linalg.norm(d["d_vertices"].astype(np.float64), axis=1) * 1000.0

        row = {
            "index": int(s["index"]),
            "case": case_name,
            "liver_share": liver_share,
            "single_piece": int(pieces == 1),
            "mask_pieces": pieces,
            "median_depth_mm": med_depth_mm,
            "depth_span_mm": depth_span_mm,
            "patch_to_liver_ratio": patch_ratio,
            "visible_share": float(s["visible"].mean()),
            "sigma_true": sigma_true,
            "sigma_pca": sigma_pca,
            "mean_disp_mm": float(disp.mean()),
            "max_disp_mm": float(disp.max()),
            "corr_p95_mm": corr_p95_mm,
            "clean_mask_cov": clean_cov,
            "sample_kb": round(size_kb, 1),
        }
        rows.append(row)
        if len(visuals) < 60:
            visuals.append({"title": f"Synth #{row['index']} ({case_name})", "mask": mask, "cloud": valid_pts})
    return rows, checks, visuals


def audit_real(real_dir: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    visuals = []
    for pdir in sorted(real_dir.iterdir()):
        if not pdir.is_dir() or not pdir.name.isdigit():
            continue
        mesh_path = pdir / "model" / "reconstructed_mesh_world_m.obj"
        if not mesh_path.exists():
            continue
        ct_range = pca_range(read_obj_vertices(mesh_path))
        frames = []
        for split in ("test_real", "train_real"):
            f = pdir / f"{split}.txt"
            if f.exists():
                frames.extend(line.strip() for line in f.read_text().splitlines() if line.strip())
        for name in frames:
            lbl_path = pdir / "real" / "labels" / name / "label.png"
            ply_path = pdir / "real" / "liverPcds" / f"{name}.ply"
            if not lbl_path.exists() or not ply_path.exists():
                continue
            lbl = np.asarray(Image.open(lbl_path))
            mask = (lbl[..., 0] > 0) if lbl.ndim == 3 else (lbl > 0)
            pts_mm = read_ply_xyz(ply_path)
            pts_m = pts_mm / 1000.0
            # Recover lens point (shared background point = mode / most frequent point, or median of non-liver pixels)
            # In P2I-LReg, the background pixels all share one identical 3D point (the shifted lens).
            n = len(pts_m)
            # Sample every 8th point for speed
            sub = pts_m[::8]
            # Find the repeated background point: most frequent rounded coordinate
            rounded = np.round(sub, 5)
            vals, counts = np.unique(rounded, axis=0, return_counts=True)
            lens = vals[int(np.argmax(counts))]
            is_liver = np.linalg.norm(sub - lens[None, :], axis=1) > 1e-4
            liver_pts = sub[is_liver] - lens[None, :]
            if len(liver_pts) < 50:
                continue
            # Ensure z > 0 (OpenCV forward)
            if np.median(liver_pts[:, 2]) < 0:
                liver_pts = -liver_pts
            med_depth_mm = float(np.median(liver_pts[:, 2]) * 1000.0)
            depth_span_mm = float((np.percentile(liver_pts[:, 2], 95) - np.percentile(liver_pts[:, 2], 5)) * 1000.0)
            patch_ratio = pca_range(liver_pts) / ct_range if ct_range > 0 else float("nan")
            liver_share = float(mask.mean())
            pieces = int(ndimage.label(mask, structure=np.ones((3, 3)))[1])
            rows.append({
                "patient": pdir.name,
                "frame": name,
                "liver_share": liver_share,
                "single_piece": int(pieces == 1),
                "mask_pieces": pieces,
                "median_depth_mm": med_depth_mm,
                "depth_span_mm": depth_span_mm,
                "patch_to_liver_ratio": patch_ratio,
            })
            if len(visuals) < 60:
                visuals.append({"title": f"Real p{pdir.name} {name}", "mask": mask, "cloud": liver_pts})
    return rows, visuals


def _fmt(vals: list[float], pct: bool = False) -> str:
    a = np.asarray([v for v in vals if np.isfinite(v)], float)
    if not len(a):
        return "n/a"
    scale = 100.0 if pct else 1.0
    suf = "%" if pct else ""
    return f"{np.median(a) * scale:.1f}{suf} [{np.percentile(a, 25) * scale:.1f}–{np.percentile(a, 75) * scale:.1f}{suf}]"


def make_panel(real_vis: list[dict], synth_vis: list[dict], out_path: Path, n_each: int = 6) -> None:
    rng = np.random.default_rng(0)
    r_sel = [real_vis[i] for i in rng.choice(len(real_vis), size=min(n_each, len(real_vis)), replace=False)] if real_vis else []
    s_sel = [synth_vis[i] for i in rng.choice(len(synth_vis), size=min(n_each, len(synth_vis)), replace=False)] if synth_vis else []
    items = r_sel + s_sel
    if not items:
        return
    fig, axes = plt.subplots(len(items), 3, figsize=(10.5, 2.1 * len(items)))
    if len(items) == 1:
        axes = axes[None, :]
    for row_i, item in enumerate(items):
        pts = item["cloud"]
        if len(pts) > 3000:
            pts = pts[rng.choice(len(pts), size=3000, replace=False)]
        axes[row_i, 0].imshow(item["mask"], cmap="gray")
        axes[row_i, 0].set_title(item["title"], fontsize=8)
        axes[row_i, 0].set_axis_off()

        axes[row_i, 1].scatter(pts[:, 0] * 1000, -pts[:, 1] * 1000, c=pts[:, 2] * 1000, s=1, cmap="viridis")
        axes[row_i, 1].set_aspect("equal", "box")
        axes[row_i, 1].set_title("Camera view (x, -y) mm", fontsize=8)
        axes[row_i, 1].tick_params(labelsize=6)

        axes[row_i, 2].scatter(pts[:, 2] * 1000, -pts[:, 1] * 1000, c=pts[:, 2] * 1000, s=1, cmap="viridis")
        axes[row_i, 2].set_aspect("equal", "box")
        axes[row_i, 2].set_title("Side view (z, -y) mm", fontsize=8)
        axes[row_i, 2].tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", type=Path, required=True)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    s_rows, checks, s_vis = audit_synthetic(args.synth)
    r_rows, r_vis = audit_real(args.real)
    write_csv(args.out / "synth_metrics.csv", s_rows)
    write_csv(args.out / "real_metrics.csv", r_rows)
    make_panel(r_vis, s_vis, args.out / "panel_real_vs_synth.png", n_each=6)

    n = checks["total"]
    s_single = 100.0 * np.mean([r["single_piece"] for r in s_rows]) if s_rows else 0.0
    r_single = 100.0 * np.mean([r["single_piece"] for r in r_rows]) if r_rows else 0.0
    lines = [
        f"# Pilot Quality Report ({n} synthetic samples vs {len(r_rows)} real P2I-LReg frames)",
        "",
        "## 1. Synthetic Integrity Checks",
        f"- Finite arrays (no NaNs): **{checks['no_nan']}/{n}**",
        f"- Orthonormal `R_true` (det = +1): **{checks['ortho_R']}/{n}**",
        f"- Sample size `< 1 MB`: **{checks['under_1mb']}/{n}** (median {np.median([r['sample_kb'] for r in s_rows]):.0f} KB, max {np.max([r['sample_kb'] for r in s_rows]):.0f} KB)",
        f"- `pixel_to_surface` p95 error `< 1 mm`: **{checks['corr_under_1mm']}/{n}** (median {np.median([r['corr_p95_mm'] for r in s_rows]):.3f} mm)",
        f"- Rendered liver covers `mask_clean` (≥ 0.99): **{checks['dice_ge_99']}/{n}**",
        "",
        "## 2. Synthetic vs Real P2I-LReg Distributions (median [p25–p75])",
        "| Metric | Real P2I-LReg (n=" + str(len(r_rows)) + ") | Synthetic Pilot (n=" + str(n) + ") |",
        "|---|---|---|",
        f"| Liver share of image | {_fmt([r['liver_share'] for r in r_rows], pct=True)} | {_fmt([r['liver_share'] for r in s_rows], pct=True)} |",
        f"| Mask in one piece | {r_single:.1f}% | {s_single:.1f}% |",
        f"| Post-PCA median depth (mm) | {_fmt([r['median_depth_mm'] for r in r_rows])} | {_fmt([r['median_depth_mm'] for r in s_rows])} |",
        f"| Post-PCA depth span p5–p95 (mm) | {_fmt([r['depth_span_mm'] for r in r_rows])} | {_fmt([r['depth_span_mm'] for r in s_rows])} |",
        f"| Patch / CT-liver length ratio (1st PC) | {_fmt([r['patch_to_liver_ratio'] for r in r_rows])} | {_fmt([r['patch_to_liver_ratio'] for r in s_rows])} |",
        f"| Visible share of liver surface | — | {_fmt([r['visible_share'] for r in s_rows], pct=True)} |",
        f"| `sigma_true` (scale error to undo) | — | {_fmt([r['sigma_true'] for r in s_rows])} |",
        f"| Shape-only deformation mean (mm) | — | {_fmt([r['mean_disp_mm'] for r in s_rows])} |",
        f"| Shape-only deformation max (mm) | — | {_fmt([r['max_disp_mm'] for r in s_rows])} |",
        "",
        f"Visual panel saved to `{args.out / 'panel_real_vs_synth.png'}`.",
    ]
    report_text = "\n".join(lines) + "\n"
    (args.out / "report.md").write_text(report_text)
    print(report_text)


if __name__ == "__main__":
    main()
