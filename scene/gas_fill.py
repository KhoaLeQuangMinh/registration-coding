"""Where the CO2 goes: the gas region in stages of insufflation, for the Blender scene.

    python -m scene.gas_fill dataset/totalsegmentator/s0050 [--head-up 20 --left-down 10]

Same model as scene/sim_gravity.py: the gas displaces the mobile abdominal contents (bowel, stomach, fat) and collects
at the top, against gravity. The entry port is placed at the umbilicus (front midline at the L3/L4 level), where the
first port / Veress needle usually goes in. The insufflated gas that sits in the space made by the lifted abdominal
wall is not shown (the wall lift is not simulated).

Writes out/sim/<case>/gas/gas_<ml>.ply (sim frame, metres) and gas/gas.json (port, gravity, gas centroid per stage).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage as ndi
from skimage import measure

from scene import wall as wall_mod
from scene.ct_scene import Case
from scene.sim_gravity import gravity_direction
from scene.sim_prep import FIXED_IN_PLACE, _save_mesh

STAGES_ML = [100, 250, 500, 750, 1000, 1250, 1500]


def umbilicus(case: Case) -> np.ndarray:
    """Front midline skin point at the level of the L3/L4 disc (world mm)."""
    zs = [case.to_world(np.argwhere(case.mask(v)).astype(float))[:, 2].mean() for v in ("vertebrae_L3", "vertebrae_L4")]
    spine_x = case.to_world(np.argwhere(case.mask("vertebrae_L3")).astype(float))[:, 0].mean()
    body = case.body()
    ijk = np.round(np.linalg.solve(case.affine[:3, :3], (np.array([spine_x, 0, np.mean(zs)]) - case.affine[:3, 3]))).astype(int)
    col = np.argwhere(body[ijk[0], :, ijk[2]])[:, 0]
    front = case.to_world(np.array([[ijk[0], col.min(), ijk[2]], [ijk[0], col.max(), ijk[2]]], float))
    return front[np.argmax(front[:, 1])]          # the anterior skin (largest y = front)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--sim", type=Path)
    ap.add_argument("--head-up", type=float, default=20.0)
    ap.add_argument("--left-down", type=float, default=10.0)
    a = ap.parse_args()
    sim = a.sim or Path("out/sim") / a.case.name
    out = sim / "gas"
    out.mkdir(exist_ok=True)
    centre = np.array(json.loads((sim / "meta.json").read_text())["centre_mm"])
    case = Case(a.case)
    w = wall_mod.derive(case)
    mobile = w.abdomen & ~case.union(FIXED_IN_PLACE)
    idx = np.argwhere(mobile)
    up = -gravity_direction(a.head_up, a.left_down)
    h = case.to_world(idx.astype(float)) @ up
    order = np.sort(h)[::-1]
    vox_ml = case.spacing.prod() / 1000
    port = umbilicus(case)
    stages = []
    for ml in STAGES_ML:
        level = order[min(int(ml / vox_ml), len(order) - 1)]
        gas = np.zeros_like(mobile)
        sel = idx[h > level]
        gas[tuple(sel.T)] = True
        lo, hi = sel.min(0) - 2, sel.max(0) + 3
        sub = ndi.gaussian_filter(gas[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32), 0.8)
        v, f, _, _ = measure.marching_cubes(sub, 0.5)
        v = case.to_world(v + lo)
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
        m = m.simplify_quadric_decimation(8000)
        _save_mesh(out / f"gas_{ml}.ply", (np.asarray(m.vertices) - centre) / 1000, np.asarray(m.triangles))
        c = case.to_world(sel.astype(float)).mean(0)
        stages.append({"ml": ml, "level_mm": float(level - centre @ up), "centroid_m": ((c - centre) / 1000).tolist()})
        print(f"{ml:5d} ml: gas centred {np.round(c - centre)} mm from the liver centre (x right, y front, z head)")
    info = {"head_up_deg": a.head_up, "left_down_deg": a.left_down, "up": up.tolist(),
            "port_m": ((port - centre) / 1000).tolist(), "stages": stages,
            "note": "gas inside the original abdominal space only; the space made by the lifted wall is not shown"}
    (out / "gas.json").write_text(json.dumps(info, indent=1))
    print("port (umbilicus) at", np.round(port - centre), "mm from the liver centre")


if __name__ == "__main__":
    main()
