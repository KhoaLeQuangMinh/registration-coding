"""Prepare a SOFA gravity simulation from a rebuilt CT scene (scene/ct_scene.py + scene/wall.py).

Writes to out/sim/<case>/ (metres, centred on the liver, RAS axes: x patient's right, y front, z head):
    liver_surface.stl       liver surface (decimated) for collision and display
    liver_volume.msh        tetrahedral liver (gmsh)
    container.stl           boundary of the space the liver may occupy: the abdominal cavity minus every other organ,
                            the body wall and the diaphragm. The liver collides with this one surface, which touches it
                            exactly where the CT says its neighbours are (no overlapping obstacles at the start).
    pins.npy                tetra-mesh node indices held fixed: the bare area (liver within PIN_MM of the IVC)
    scene/*.ply             static meshes for Blender (organs, skeleton, wall, diaphragm, skin)
    meta.json               centre, sizes, counts

    python -m scene.sim_prep dataset/totalsegmentator/s0050
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage as ndi

from scene import wall as wall_mod
from scene.ct_scene import GROUPS, Case, mesh_from_mask

PIN_MM = 5.0               # liver within this distance of the IVC is the bare area: held fixed
TET_SIZE_MM = 8.0          # tetrahedron edge length
LIVER_SURFACE_TRIS = 6000  # collision surface resolution
CONTAINER_MARGIN_MM = 60   # only the container within this distance of the liver is kept
# Not obstacles: the liver itself, and the gallbladder, which sits in the liver's bed and moves with it
NOT_OBSTACLES = {"liver", "gallbladder"}


def _save_mesh(path: Path, v: np.ndarray, f: np.ndarray):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(path), m)


def tetrahedralise(surface_stl: Path, out_msh: Path, size_m: float) -> int:
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.merge(str(surface_stl))
    gmsh.model.mesh.createTopology()
    s = gmsh.model.getEntities(2)
    loop = gmsh.model.geo.addSurfaceLoop([e[1] for e in s])
    gmsh.model.geo.addVolume([loop])
    gmsh.model.geo.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", size_m * 0.6)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size_m)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.model.mesh.generate(3)
    gmsh.write(str(out_msh))
    gmsh.finalize()
    import meshio
    return sum(len(c.data) for c in meshio.read(out_msh).cells if c.type == "tetra")


def prepare(folder: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene").mkdir(exist_ok=True)
    case = Case(folder)
    w = wall_mod.derive(case)
    liver = case.mask("liver")
    sp = case.spacing

    # Liver surface (mm, world) -> centre -> metres
    lv, lf = mesh_from_mask(case, liver, LIVER_SURFACE_TRIS, smooth=1.0)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(lv), o3d.utility.Vector3iVector(lf))
    m.remove_duplicated_vertices(); m.remove_degenerate_triangles(); m.remove_non_manifold_edges()
    assert m.is_watertight(), "liver surface must be closed for tetrahedralisation"
    centre = np.asarray(m.vertices).mean(0)
    to_m = lambda v: (np.asarray(v) - centre) / 1000.0
    _save_mesh(out / "liver_surface.stl", to_m(m.vertices), np.asarray(m.triangles))
    n_tets = tetrahedralise(out / "liver_surface.stl", out / "liver_volume.msh", TET_SIZE_MM / 1000)

    # Allowed space: liver + free cavity (below the diaphragm, not wall, not another organ). Cropped near the liver.
    others = case.union([n for names, *_ in GROUPS.values() for n in names if n not in NOT_OBSTACLES]
                        + ["inferior_vena_cava", "portal_vein_and_splenic_vein", "adrenal_gland_right",
                           "adrenal_gland_left", "esophagus", "urinary_bladder"])
    allowed = liver | case.mask("gallbladder") | (w.abdomen & ~others & ~w.wall)
    idx = np.argwhere(liver)
    marg = int(CONTAINER_MARGIN_MM / sp[0])
    lo, hi = np.maximum(idx.min(0) - marg, 0), np.minimum(idx.max(0) + marg + 1, liver.shape)
    crop = np.zeros_like(allowed)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    crop[sl] = allowed[sl]
    lab, _ = ndi.label(crop)
    crop = lab == np.bincount(lab[liver]).argmax()           # the free space connected to the liver
    # Container surface placed half a voxel outside the allowed space (level 0.3 instead of 0.5), so the liver
    # starts just inside it rather than overlapping
    from skimage import measure
    sub = ndi.gaussian_filter(crop[sl].astype(np.float32), 0.7)
    cv, cf, _, _ = measure.marching_cubes(np.pad(sub, 1), 0.3)
    cv = case.to_world(cv - 1 + lo)
    cm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(cv), o3d.utility.Vector3iVector(cf))
    cm = cm.simplify_quadric_decimation(40000)
    cm.remove_degenerate_triangles(); cm.remove_unreferenced_vertices()
    _save_mesh(out / "container.stl", to_m(cm.vertices), np.asarray(cm.triangles))

    # Pins: tetra nodes within PIN_MM of the IVC
    import meshio
    nodes = meshio.read(out / "liver_volume.msh").points * 1000 + centre       # world mm
    ivc_dist = ndi.distance_transform_edt(~case.mask("inferior_vena_cava"), sampling=sp)
    ijk = np.round(np.linalg.solve(case.affine[:3, :3], (nodes - case.affine[:3, 3]).T).T).astype(int)
    ijk = np.clip(ijk, 0, np.array(liver.shape) - 1)
    pins = np.nonzero(ivc_dist[ijk[:, 0], ijk[:, 1], ijk[:, 2]] <= PIN_MM)[0]
    np.save(out / "pins.npy", pins)

    # Static scene for Blender (metres, same centring)
    bones = case.union([n for n in wall_mod.WALL_STRUCTURES if not n.startswith(("autochthon", "iliopsoas", "gluteus"))])
    statics = {name: (case.union(masks), color, ntri) for name, (masks, color, _, ntri) in GROUPS.items()
               if name != "liver"}
    statics["body wall (muscle)"] = (w.wall & ~bones, "#b5726a", 40000)
    statics["skin"] = (case.body(), "#d9b8a0", 30000)
    colors = {}
    for name, (mask, color, ntri) in statics.items():
        r = mesh_from_mask(case, mask, ntri, smooth=1.5 if name == "skin" else 1.0)
        if r is not None:
            fn = name.replace(" ", "_").replace("+", "and").replace("(", "").replace(")", "") + ".ply"
            _save_mesh(out / "scene" / fn, to_m(r[0]), r[1])
            colors[fn] = color
    dv, df = wall_mod.diaphragm_mesh(case, w.diaphragm_z)
    _save_mesh(out / "scene" / "diaphragm.ply", to_m(dv), df)
    colors["diaphragm.ply"] = "#5b9bc4"

    body_y = np.argwhere(case.body())[:, 1]
    meta = {"case": folder.name, "centre_mm": centre.tolist(), "axes": "RAS: x patient's right, y front, z head",
            "liver_volume_ml": float(liver.sum() * sp.prod() / 1000), "tetrahedra": int(n_tets),
            "nodes": int(len(nodes)), "pins": int(len(pins)),
            "bed_y_m": float((case.to_world(np.array([[0, body_y.min(), 0]]))[0, 1] - centre[1]) / 1000),
            "colors": colors}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# What the liver is surrounded by, treated as a fluid (scene/sim_gravity.py): the abdominal contents that can move
# out of its way. Retroperitoneal organs stay where they are (they are obstacles in the container instead).
FIXED_IN_PLACE = ["liver", "gallbladder", "kidney_left", "kidney_right", "adrenal_gland_left", "adrenal_gland_right",
                  "aorta", "inferior_vena_cava", "portal_vein_and_splenic_vein", "pancreas", "duodenum", "esophagus"]
CAVITY_STEP = 2            # keep every 2nd voxel per axis for the gas-volume points


def density_from_hu(hu: np.ndarray) -> np.ndarray:
    """Approximate tissue density (kg/m3) from CT number: water 1000, air 0, fat ~900. Contrast is clipped."""
    return 1000.0 + np.clip(hu, -1000, 100)


def prepare_fluid(folder: Path, out: Path) -> dict:
    """Writes cavity_points.npy (the mobile abdominal contents, sim frame, metres; the gas displaces these) and adds
    their density to meta.json."""
    case = Case(folder)
    w = wall_mod.derive(case)
    meta = json.loads((out / "meta.json").read_text())
    centre = np.array(meta["centre_mm"])
    mobile = w.abdomen & ~case.union(FIXED_IN_PLACE)
    rho = density_from_hu(case.ct[mobile].astype(float))
    sub = np.zeros_like(mobile)
    s = CAVITY_STEP
    sub[::s, ::s, ::s] = mobile[::s, ::s, ::s]
    pts = (case.to_world(np.argwhere(sub).astype(float)) - centre) / 1000.0
    np.save(out / "cavity_points.npy", pts.astype(np.float32))
    meta.update(fluid_density=float(rho.mean()), mobile_contents_ml=float(mobile.sum() * case.spacing.prod() / 1000),
                cavity_point_ml=float(case.spacing.prod() * s ** 3 / 1000),
                fluid_note="mean density of the mobile abdominal contents (bowel, stomach, fat, spleen), from CT "
                           "numbers: 1000 + HU kg/m3, HU clipped to [-1000, 100]")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return {k: meta[k] for k in ("fluid_density", "mobile_contents_ml", "cavity_point_ml")}


# Liver attachments (scene/sim_gravity.py --ligaments). Each region is a set of liver surface vertices, found from
# segmented landmarks; the springs act on the tetra nodes there. Distances in mm.
UPPER_IVC_MM = 25          # top of the retrohepatic IVC: where the hepatic veins join (stiffer)
LEFT_TIP_MM = 25           # left triangular ligament: diaphragm contact in the leftmost part of the left lobe
RIGHT_TIP_PCT = 85         # right triangular ligament: the most lateral 15% of the bare area
SOFT_CONTAINER_MM = 3.0    # container triangles this close to a soft neighbour are removed (soft contact instead)
SOFT_NEIGHBOURS = {"stomach": ["stomach"], "kidney_fat": ["kidney_right", "adrenal_gland_right"]}


def _surface(out: Path, centre: np.ndarray):
    """Liver surface as SOFA loads it (unique STL vertices), world mm, with outward normals and vertex areas."""
    import meshio
    stl = meshio.read(out / "liver_surface.stl")
    v, inv = np.unique(stl.points.astype(np.float64), axis=0, return_inverse=True)
    tri = inv.reshape(-1)[stl.cells_dict["triangle"]]
    a, b, c = (v[tri[:, i]] for i in range(3))
    fn = 0.5 * np.cross(b - a, c - a)
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        fn = -fn
    n = np.zeros_like(v)
    area = np.zeros(len(v))
    for i in range(3):
        np.add.at(n, tri[:, i], fn)
        np.add.at(area, tri[:, i], np.linalg.norm(fn, axis=1) / 3)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return v * 1000 + centre, n, area                  # mm, unit normals, m2 (the STL is in metres)


def prepare_attachments(folder: Path, out: Path) -> dict:
    """Writes attachments.npz (regions -> tetra nodes, weights, pull directions) and container_rigid.stl."""
    import meshio
    from scipy.spatial import cKDTree
    from scene.ct_scene import CONTACTS, classify_liver_surface
    case = Case(folder)
    w = wall_mod.derive(case)
    case.derived = {"@wall": w.wall, "@diaphragm": wall_mod.diaphragm_voxels(w.diaphragm_z, case.ct.shape)}
    meta = json.loads((out / "meta.json").read_text())
    centre = np.array(meta["centre_mm"])
    v, nrm, area = _surface(out, centre)
    cls = classify_liver_surface(case, v)
    k = {name: i for i, (name, *_) in enumerate(CONTACTS)}
    liver = case.mask("liver")

    def world(mask):
        return case.to_world(np.argwhere(mask).astype(float))

    ivc_near = world(case.mask("inferior_vena_cava") & (ndi.distance_transform_edt(~liver, sampling=case.spacing) < 5))
    kidney_top = world(case.mask("kidney_right"))[:, 2].max()
    ivc = cls == k["bare area (IVC)"]
    diaph = cls == k["diaphragm"]
    bare = diaph & (v[:, 0] > ivc_near[:, 0].mean()) & (v[:, 1] < ivc_near[:, 1].max()) & (v[:, 2] > kidney_top)
    right_tri = bare & (v[:, 0] >= np.percentile(v[bare, 0], RIGHT_TIP_PCT))
    bare &= ~right_tri
    left_tri = diaph & (v[:, 0] <= v[:, 0].min() + LEFT_TIP_MM)
    hilum = cls == k["hilum (portal vein)"]
    # hepatoduodenal ligament: from the hilum towards the nearest duodenum (pull direction: away from the duodenum)
    _, idx = ndi.distance_transform_edt(~case.mask("duodenum"), sampling=case.spacing, return_indices=True)
    ijk = np.clip(np.round(np.linalg.solve(case.affine[:3, :3], (v - case.affine[:3, 3]).T).T).astype(int), 0,
                  np.array(liver.shape) - 1)
    anchor = case.to_world(idx[:, ijk[:, 0], ijk[:, 1], ijk[:, 2]].T.astype(float))
    away_duod = (v - anchor) / np.maximum(np.linalg.norm(v - anchor, axis=1, keepdims=True), 1e-6)
    upper = ivc & (v[:, 2] > ivc_near[:, 2].max() - UPPER_IVC_MM)

    # one-sided regions: pull direction u, active when the node moves along u
    regions = {
        "ivc": (ivc, np.where(upper, 3.0, 1.0), None),                 # hepatic veins at the top: 3x weight
        "bare_area": (bare, np.ones(len(v)), None),
        "right_triangular": (right_tri, np.ones(len(v)), -nrm),         # taut when pulled away from the diaphragm
        "left_triangular": (left_tri, np.ones(len(v)), -nrm),
        "hepatoduodenal": (hilum, np.ones(len(v)), away_duod),          # taut when moving away from the duodenum
        "stomach": (cls == k["stomach"], np.ones(len(v)), nrm),         # resists moving into the stomach
        "kidney_fat": (cls == k["right kidney / adrenal"], np.ones(len(v)), nrm),
    }
    nodes = meshio.read(out / "liver_volume.msh").points * 1000 + centre
    dist, nearest = cKDTree(nodes).query(v)
    save = {}
    summary = {"surface_to_node_max_mm": float(dist.max())}
    for name, (m, wgt, u) in regions.items():
        wa = area[m] * wgt[m]
        save[f"{name}_nodes"] = nearest[m]
        save[f"{name}_weights"] = wa / wa.sum()
        save[f"{name}_area_m2"] = np.array(area[m].sum())
        if u is not None:
            save[f"{name}_dir"] = u[m]
        summary[name] = {"vertices": int(m.sum()), "area_cm2": round(float(area[m].sum() * 1e4), 1)}
    np.savez(out / "attachments.npz", **save)

    # Rigid container without the soft neighbours' patches
    box = o3d.io.read_triangle_mesh(str(out / "container.stl"))
    box.remove_duplicated_vertices()
    bv = np.asarray(box.vertices) * 1000 + centre
    bijk = np.clip(np.round(np.linalg.solve(case.affine[:3, :3], (bv - case.affine[:3, 3]).T).T).astype(int), 0,
                   np.array(liver.shape) - 1)
    soft = np.zeros(len(bv), bool)
    for names in SOFT_NEIGHBOURS.values():
        d = ndi.distance_transform_edt(~case.union(names), sampling=case.spacing)
        soft |= d[tuple(bijk.T)] < SOFT_CONTAINER_MM
    t = np.asarray(box.triangles)
    keep = ~soft[t].all(1)
    _save_mesh(out / "container_rigid.stl", np.asarray(box.vertices), t[keep])
    summary["container_triangles_removed"] = int((~keep).sum())
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fluid-only", action="store_true", help="only (re)write the fluid/gas inputs")
    ap.add_argument("--attachments-only", action="store_true", help="only (re)write the ligament attachments")
    a = ap.parse_args()
    if a.attachments_only:
        print(json.dumps(prepare_attachments(a.case, a.out or Path("out/sim") / a.case.name), indent=1))
        return
    if a.fluid_only:
        print(json.dumps(prepare_fluid(a.case, a.out or Path("out/sim") / a.case.name), indent=1))
        return
    meta = prepare(a.case, a.out or Path("out/sim") / a.case.name)
    prepare_fluid(a.case, a.out or Path("out/sim") / a.case.name)
    prepare_attachments(a.case, a.out or Path("out/sim") / a.case.name)
    print(json.dumps({k: v for k, v in meta.items() if k != "colors"}, indent=1))


if __name__ == "__main__":
    main()
