"""Test C: LLR-LUS (Rabbani et al.), scored with the official criteria (lus_eval/score.py: TRE and IC).

LLR-LUS ships laparoscope images only, so the intraop point cloud is built the way P2I-LReg built theirs
(Zhou et al., TMI 2025, Sec. III-C):
  1. relative depth from Depth Anything V1 (Large) on the image; its output is relative inverse depth, which
     P2I-LReg inverted (their cloud depth correlates -0.87 to -0.98 with the raw output), so depth = 1 / output;
  2. keep the liver pixels (your hand-drawn masks), back-project with the camera matrix;
  3. scale: sigma = (preop model's extent along its principal axis) / (cloud's extent along its principal axis).
Two necessary differences, both because LLR-LUS is scored in the true camera frame (mm):
  - pixels are undistorted first (LLR-LUS calibration has radial distortion; P2I-LReg's has none);
  - the cloud is scaled about the camera centre (P2I-LReg scales about the cloud's bounding-box centre, which
    moves it off its own pixels).
Then: shared rigid step (bench.rigid) -> method -> the tumour moved with the liver -> one STL per image in OpenGL
camera axes -> official score. Everything stays on this computer (LLR-LUS is research-use only); outputs go
under dataset/ (git-ignored).

    python -m bench.test_c [--device mps]
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from bench import rigid

DATASET = Path("dataset/lus-evaluation/data/Dataset")
MASKS = Path("dataset/lus-evaluation/masks_manual")
OUT = Path("dataset/lus-evaluation/results/bench")
DEPTH_MODEL = "LiheYoung/depth-anything-large-hf"
CLOUD_VOXEL_MM = 2.0


def camera(patient: int):
    root = ET.parse(DATASET / f"Patient{patient}/Lap Images/CameraParameters").getroot()
    g = lambda k: float(root.find(k).text)
    K = np.array([[g("fx"), g("skew"), g("cx")], [0, g("fy"), g("cy")], [0, 0, 1]])
    dist = np.array([g("k1"), g("k2"), g("p1"), g("p2"), g("k3")])
    return K, dist


def mesh(path: Path) -> o3d.geometry.TriangleMesh:
    m = o3d.io.read_triangle_mesh(str(path))
    m.remove_duplicated_vertices()
    return m


def principal_extent(points: np.ndarray) -> float:
    c = points - points.mean(0)
    axis = np.linalg.eigh(c.T @ c / len(c))[1][:, -1]
    proj = c @ axis
    return float(proj.max() - proj.min())


def intraop_cloud(image_bgr, mask, K, dist, depth_pipe, liver_mm: np.ndarray) -> tuple[np.ndarray, float]:
    """P2I-LReg-style liver point cloud in the camera frame, mm."""
    from PIL import Image
    out = depth_pipe(Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)))["predicted_depth"]
    disp = np.asarray(out.squeeze().cpu().numpy() if hasattr(out, "cpu") else out, float)
    disp = cv2.resize(disp, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    v, u = np.nonzero(mask)
    z = 1.0 / np.maximum(disp[v, u], 1e-6)
    xy = cv2.undistortPoints(np.c_[u, v].astype(np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    cloud = np.c_[xy * z[:, None], z]
    sigma = principal_extent(liver_mm) / principal_extent(cloud)
    cloud = cloud * sigma                                   # about the camera centre: keeps its own pixels
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud)).voxel_down_sample(CLOUD_VOXEL_MM)
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return np.asarray(pc.points), sigma


def write_stl(path: Path, vertices: np.ndarray, faces: np.ndarray):
    """Binary STL; vertices given in OpenCV camera axes (mm), written in OpenGL axes as the scorer expects."""
    gl = vertices * np.array([1, -1, -1])
    tri = gl[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"bench test_c".ljust(80, b" "))
        f.write(struct.pack("<I", len(faces)))
        rec = np.zeros(len(faces), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        rec["n"], rec["v"] = normals, tri
        f.write(rec.tobytes())


def score(method_dir: Path) -> str:
    return subprocess.run([sys.executable, "lus_eval/score.py", "--method-dir", str(method_dir)],
                          capture_output=True, text=True, check=True).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--no-pivots", action="store_true")
    a = ap.parse_args()

    from transformers import pipeline
    depth_pipe = pipeline("depth-estimation", model=DEPTH_MODEL, device=a.device)
    pivots = None
    if not a.no_pivots:
        from bench.pivots import Pivots
        from bench.test_b import surface_polydata
        pivots = Pivots(device="cpu")

    methods = {"rigid_only": OUT / "rigid_only"}
    if pivots:
        methods["pivots_v5"] = OUT / "pivots_v5"
    log = []
    for p in range(1, 5):
        K, dist = camera(p)
        liver, tumour = mesh(DATASET / f"Patient{p}/Preoperative Model/Liver.stl"), \
            mesh(DATASET / f"Patient{p}/Preoperative Model/Tumour.stl")
        Lv, Lf = np.asarray(liver.vertices), np.asarray(liver.triangles)
        Tv, Tf = np.asarray(tumour.vertices), np.asarray(tumour.triangles)
        o3d.utility.random.seed(0)
        liver_samples = np.asarray(liver.sample_points_uniformly(200000).points)
        names = sorted(f.stem for f in (DATASET / f"Patient{p}/LUS Segmentation/json").glob("*.json"))
        for name in names:
            image = cv2.imread(str(DATASET / f"Patient{p}/Lap Images/{name}.png"))
            mask = cv2.imread(str(MASKS / f"Patient{p}/{name}.png"), cv2.IMREAD_GRAYSCALE) > 127
            cloud_mm, sigma = intraop_cloud(image, mask, K, dist, depth_pipe, Lv)
            rig = rigid.align(liver_samples / 1000, cloud_mm / 1000)
            T = rig.transform.copy()
            T[:3, 3] *= 1000                                   # same rotation, translation in mm
            L_cam, T_cam = rigid.apply(T, Lv), rigid.apply(T, Tv)
            write_stl(methods["rigid_only"] / f"Patient{p}/{name}.stl", T_cam, Tf)
            row = {"patient": p, "image": name, "cloud_points": len(cloud_mm), "sigma": sigma,
                   "rigid_fitness": rig.fitness, "rigid_rmse_mm": rig.rmse_m * 1000,
                   "cloud_depth_mm": [float(cloud_mm[:, 2].min()), float(cloud_mm[:, 2].max())]}
            if pivots:
                deformation = pivots.register(surface_polydata(L_cam / 1000, Lf), cloud_mm / 1000)
                T_def = deformation.apply(T_cam / 1000) * 1000
                write_stl(methods["pivots_v5"] / f"Patient{p}/{name}.stl", T_def, Tf)
                row["tumour_moved_by_pivots_mm"] = float(np.linalg.norm(T_def - T_cam, axis=1).mean())
            log.append(row)
            print(f"P{p} {name}: cloud {len(cloud_mm)} pts, depth {row['cloud_depth_mm'][0]:.0f}-"
                  f"{row['cloud_depth_mm'][1]:.0f} mm, rigid fit {rig.fitness:.2f}"
                  + (f", PIVOTS moved tumour {row['tumour_moved_by_pivots_mm']:.1f} mm" if pivots else ""), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(log, open(OUT / "frames.json", "w"), indent=1)
    report = ["# Test C: LLR-LUS (official TRE / IC)", ""]
    for m, d in methods.items():
        s = score(d)
        report += [f"## {m}", "", "```", s.strip(), "```", ""]
        print(f"--- {m}\n{s}")
    ref = score(Path("dataset/lus-evaluation/results/Registration Methods/Koo"))
    report += ["## Reference: Koo et al. (published results, rescored)", "", "```", ref.strip(), "```"]
    (OUT / "results.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
