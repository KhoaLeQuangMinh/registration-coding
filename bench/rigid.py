"""The shared rigid step every method in the benchmark runs first (PIVOTS only does the non-rigid part).

Standard and deterministic: FPFH features + RANSAC for a global initial pose (partial view against the whole
model), then point-to-plane ICP to refine it. Open3D's reference implementations; all parameters are fixed here
so every method sees the same rigid alignment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d

VOXEL_M = 0.004               # 4 mm: downsampling for features (liver ~ 0.2 m)
FPFH_RADIUS = 5 * VOXEL_M
NORMAL_RADIUS = 2 * VOXEL_M
RANSAC_DIST = 1.5 * VOXEL_M
RANSAC_ITER, RANSAC_CONF = 1_000_000, 0.999
ICP_DIST = 2 * VOXEL_M
SEED = 0


@dataclass
class RigidResult:
    transform: np.ndarray     # 4x4, maps source (preop) points into the target (intraop) frame
    fitness: float            # share of source points with a target point within ICP_DIST after ICP
    rmse_m: float             # RMS distance of those inlier pairs


def _cloud(points: np.ndarray):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=float)))
    pc = pc.voxel_down_sample(VOXEL_M)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS, max_nn=30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pc, o3d.geometry.KDTreeSearchParamHybrid(radius=FPFH_RADIUS, max_nn=100))
    return pc, fpfh


def align(source_points: np.ndarray, target_points: np.ndarray) -> RigidResult:
    """Rigidly align source (the preop liver, metres) to target (the intraop partial cloud, metres)."""
    o3d.utility.random.seed(SEED)
    src, src_f = _cloud(source_points)
    tgt, tgt_f = _cloud(target_points)
    reg = o3d.pipelines.registration
    coarse = reg.registration_ransac_based_on_feature_matching(
        src, tgt, src_f, tgt_f, True, RANSAC_DIST,
        reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(RANSAC_DIST)],
        reg.RANSACConvergenceCriteria(RANSAC_ITER, RANSAC_CONF))
    # Refine; fitness is measured on the partial target side, which is the part that should overlap.
    fine = reg.registration_icp(tgt, src, ICP_DIST, np.linalg.inv(coarse.transformation),
                                reg.TransformationEstimationPointToPlane())
    return RigidResult(np.linalg.inv(fine.transformation), float(fine.fitness), float(fine.inlier_rmse))


def apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]
