"""Test B: P2I-LReg in-vivo frames (Zhou et al., TMI 2025), scored the way Self-P2IR's tester scores them.

Per frame: the preop liver model is rigidly aligned to the intraop point cloud (bench.rigid, shared by every
method), then deformed by the method. Two kinds of numbers:

  Comparable with the P2I-LReg paper (reproduces Self-P2IR tester.test_thr() and datasets/dataset.py):
    dice_p2i  Dice (%) between the annotated liver mask and the silhouette of the deformed model, rendered the
              way Self-P2IR renders it: about the cloud's bounding-box centre, scaled by 1/scale, projected with
              the calibrated camera matrix. Smooth term 1, as in their BinaryDiceLoss.
    cd_p2i    Their "CD (mm)": 1000 * mean(d1^2 + d2^2) over 8192 sampled target and source points, with
              SQUARED distances in metres (their CUDA Chamfer returns squared distances). Not millimetres.

  Geometrically consistent versions (ours):
    dice      the same silhouette, but projected with the principal point the cloud was actually built with
              (fitted from the cloud's own pixels). P2I-LReg clouds use the image centre, not the calibrated
              principal point, so dice_p2i is drawn tens of pixels off even for a perfect registration.
    cd_mm     mean of the two directional nearest-neighbour distances, in mm.
    cd_view_mm  mean distance from the intraop cloud to the deformed model, in mm (the visible part only).

Cloud facts (checked on patient 01): one point per image pixel (row-major, 1080 x 1920), liver pixels are
the coloured ones (equal to the mask), background pixels all share one point. Units: mm, already scaled to
the preop model's size.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import yaml
from scipy.spatial import cKDTree

H, W = 1080, 1920          # most patients; patient 05 is 2160 x 3840 (Self-P2IR datasets/dataset.py special-cases it)
N_CD_POINTS = 8192            # Self-P2IR configs/test/main_config.yaml: max_points


@dataclass
class Frame:
    patient: str
    name: str
    split: str                # which list it came from: test_real / train_real
    target: np.ndarray        # (n, 3) m: the intraop cloud after Self-P2IR's filtering, OpenCV camera axes
    mask: np.ndarray          # (h, w) bool: annotated liver, at the image's own resolution
    K: np.ndarray             # calibrated camera matrix
    scale: float
    bbox_center: np.ndarray   # (3,) m: centre of the raw cloud's bounding box
    principal_point_cloud: np.ndarray  # (2,) px: the principal point the cloud was built with (fitted)


@dataclass
class Model:
    vertices: np.ndarray      # (n, 3) m
    faces: np.ndarray         # (m, 3)
    samples: np.ndarray       # (k, 3) m: Self-P2IR's 200k uniform samples, 0.6 mm voxel-downsampled


def load_model(case_dir: Path) -> Model:
    mesh = o3d.io.read_triangle_mesh(str(case_dir / "model/reconstructed_mesh_world_m.obj"))
    o3d.utility.random.seed(0)
    samples = mesh.sample_points_uniformly(200000).voxel_down_sample(voxel_size=0.0006)
    return Model(np.asarray(mesh.vertices, float), np.asarray(mesh.triangles), np.asarray(samples.points, float))


def frame_names(case_dir: Path):
    for split in ("test_real", "train_real"):
        f = case_dir / f"{split}.txt"
        if f.exists():
            for line in f.read_text().split():
                yield split, line.strip()


def load_frame(case_dir: Path, split: str, name: str) -> Frame:
    K = np.array(yaml.safe_load(open(case_dir / "real/CAM_K.yml"))["00000"][0]["cam_K"], float).reshape(3, 3)
    raw = o3d.io.read_point_cloud(str(case_dir / f"real/liverPcds/{name}.ply"))
    bbox_center = np.asarray(raw.get_axis_aligned_bounding_box().get_center()) / 1000.0
    # Self-P2IR datasets/dataset.py, real branch:
    pc = raw.uniform_down_sample(every_k_points=8).remove_duplicated_points()
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    target = np.asarray(pc.points) / 1000.0
    target = target[~np.all(target == 0.0, axis=-1)]
    mask = np.array(cv2.imread(str(case_dir / f"real/labels/{name}/label.png")))[..., 2] > 0
    scale = float(np.loadtxt(case_dir / f"real/scale/{name}.txt"))

    # Principal point the cloud was built with: project the liver pixels' own points with the rendering
    # transform and the calibrated focal lengths, and see where they land on average.
    # The cloud is an organised grid, possibly at a lower resolution than the mask (16:9 in every case).
    n = len(raw.points)
    hc = int(round(np.sqrt(n * 9 / 16)))
    wc = n // hc
    assert hc * wc == n, f"{case_dir.name}/{name}: cloud of {n} points is not a 16:9 grid"
    pts = np.asarray(raw.points).reshape(hc, wc, 3)
    v, u = np.nonzero(mask)
    cam = to_camera(pts[v * hc // mask.shape[0], u * wc // mask.shape[1]] / 1000.0, bbox_center, scale)
    pp = np.array([np.median(u - K[0, 0] * cam[:, 0] / cam[:, 2]), np.median(v - K[1, 1] * cam[:, 1] / cam[:, 2])])
    return Frame(case_dir.name, name, split, target, mask, K, scale, bbox_center, pp)


def to_camera(points_m: np.ndarray, bbox_center: np.ndarray, scale: float) -> np.ndarray:
    """Self-P2IR's rendering transform (models/mynetwork.py): scale about the bounding-box centre by 1/scale."""
    return bbox_center + (points_m - bbox_center) / scale


def render_silhouette(vertices_cam: np.ndarray, faces: np.ndarray, fx, fy, cx, cy, shape=(H, W)) -> np.ndarray:
    z = vertices_cam[:, 2]
    if np.any(z <= 0):
        faces = faces[(z[faces] > 0).all(axis=1)]
    uv = np.stack([fx * vertices_cam[:, 0] / z + cx, fy * vertices_cam[:, 1] / z + cy], axis=1)
    img = np.zeros(shape, np.uint8)
    tris = np.round(uv[faces] * 16).astype(np.int32)            # 4 bits of sub-pixel precision
    cv2.fillPoly(img, list(tris), 1, lineType=cv2.LINE_8, shift=4)
    return img.astype(bool)


def dice_p2i(pred: np.ndarray, gt: np.ndarray) -> float:
    """Self-P2IR lib/loss.py BinaryDiceLoss (smooth=1, p=2), as 1 - loss, in percent."""
    p, g = pred.astype(float).ravel(), gt.astype(float).ravel()
    return float((2 * (p * g).sum() + 1) / ((p ** 2).sum() + (g ** 2).sum() + 1) * 100)


def chamfer(target: np.ndarray, source: np.ndarray, rng: np.random.Generator) -> dict:
    def fixed(n_pts):  # Self-P2IR: random subset if too many, wrap-pad if too few
        if len(n_pts) > N_CD_POINTS:
            return n_pts[rng.permutation(len(n_pts))[:N_CD_POINTS]]
        return np.pad(n_pts, ((0, N_CD_POINTS - len(n_pts)), (0, 0)), mode="wrap")
    t, s = fixed(target), fixed(source)
    d1 = cKDTree(s).query(t)[0]      # each target point -> nearest source point
    d2 = cKDTree(t).query(s)[0]
    return {"cd_p2i": float(np.mean(d1 ** 2 + d2 ** 2) * 1000.0),
            "cd_mm": float((d1.mean() + d2.mean()) / 2 * 1000.0),
            "cd_view_mm": float(d1.mean() * 1000.0)}


def evaluate(frame: Frame, model: Model, deformed_vertices: np.ndarray, deformed_samples: np.ndarray,
             seed: int = 0) -> dict:
    """Scores for one frame, given the method's deformed model in the target (cloud) frame."""
    rng = np.random.default_rng(seed)
    cam = to_camera(deformed_vertices, frame.bbox_center, frame.scale)
    K = frame.K
    sil_p2i = render_silhouette(cam, model.faces, K[0, 0], K[1, 1], K[0, 2], K[1, 2], frame.mask.shape)
    sil = render_silhouette(cam, model.faces, K[0, 0], K[1, 1], *frame.principal_point_cloud, shape=frame.mask.shape)
    return {"dice_p2i": dice_p2i(sil_p2i, frame.mask), "dice": dice_p2i(sil, frame.mask),
            **chamfer(frame.target, deformed_samples, rng)}


def case_dirs(root: Path):
    return sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"\d+", p.name)
                  and (p / "model/reconstructed_mesh_world_m.obj").exists())
