"""Rebuild a patient's abdominal scene from one TotalSegmentator case (CT + 117 masks).

Step 1 of the anatomically grounded pipeline: look at what is there before simulating anything.
    - meshes of the liver and its neighbours, in the CT's world frame (RAS, mm);
    - the body outline from the CT itself (TotalSegmentator has no abdominal wall class);
    - for every point of the liver surface, which neighbour it touches (contact map). These contacts are where
      the real anchors and supports are: IVC = bare area (pins), lung base across the diaphragm = diaphragm
      contact, portal vein = hilum (hepatoduodenal ligament), stomach / kidney / colon = what it rests on.

    python -m scene.ct_scene dataset/totalsegmentator/s0050 [--out out/scene/s0050.html]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import open3d as o3d
from scipy import ndimage as ndi
from skimage import measure

# Neighbours, grouped as a surgeon would name them. Each group: (masks, colour, opacity, max triangles).
GROUPS = {
    "liver": (["liver"], "#b5533c", 1.0, 40000),
    "inferior vena cava": (["inferior_vena_cava"], "#3d5a9e", 1.0, 6000),
    "portal + splenic vein": (["portal_vein_and_splenic_vein"], "#7b5ea7", 1.0, 6000),
    "aorta": (["aorta"], "#c0392b", 1.0, 6000),
    "gallbladder": (["gallbladder"], "#5c8a3a", 1.0, 3000),
    "stomach": (["stomach"], "#d9a066", 0.85, 8000),
    "duodenum": (["duodenum"], "#e0b97a", 0.85, 4000),
    "pancreas": (["pancreas"], "#e8c95a", 0.85, 4000),
    "spleen": (["spleen"], "#8e3b5e", 0.9, 4000),
    "kidneys": (["kidney_left", "kidney_right"], "#9c4a3a", 0.9, 6000),
    "colon": (["colon"], "#c98f6b", 0.6, 12000),
    "small bowel": (["small_bowel"], "#e3a98c", 0.45, 12000),
    "heart": (["heart"], "#a33b3b", 0.5, 6000),
    "lungs": (["lung_lower_lobe_left", "lung_lower_lobe_right", "lung_middle_lobe_right",
               "lung_upper_lobe_left", "lung_upper_lobe_right"], "#9fb8c9", 0.25, 12000),
    "ribs + sternum": ([f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)]
                       + ["sternum", "costal_cartilages"], "#d8d2c4", 1.0, 20000),
    "spine + pelvis": ([f"vertebrae_{v}" for v in ["T7", "T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5",
                                                    "S1"]] + ["sacrum", "hip_left", "hip_right"],
                       "#cfc8b8", 1.0, 16000),
}

# Liver contact classes: which neighbour is within reach of a liver surface point. Order = priority.
# Masks are TotalSegmentator names, or the derived "@diaphragm" / "@wall" (scene/wall.py). Reach (mm): the diaphragm
# sheet is its centre line, ~3 mm above the liver, so it gets a little more.
CONTACTS = [
    ("bare area (IVC)", ["inferior_vena_cava"], 5.0, "#3d5a9e"),
    ("hilum (portal vein)", ["portal_vein_and_splenic_vein"], 5.0, "#7b5ea7"),
    ("diaphragm", ["@diaphragm"], 7.0, "#5b9bc4"),
    ("body wall (front / side)", ["@wall"], 5.0, "#c9a227"),
    ("gallbladder bed", ["gallbladder"], 4.0, "#5c8a3a"),
    ("stomach", ["stomach"], 4.0, "#d9a066"),
    ("duodenum / pancreas", ["duodenum", "pancreas"], 4.0, "#e0b97a"),
    ("right kidney / adrenal", ["kidney_right", "adrenal_gland_right"], 4.0, "#9c4a3a"),
    ("colon", ["colon"], 4.0, "#c98f6b"),
]
FREE = ("free surface", "#d98b74")
BODY_HU = -500          # air vs. tissue


@dataclass
class MeshData:
    name: str
    vertices: np.ndarray            # (n, 3) mm, world (RAS)
    faces: np.ndarray               # (m, 3)
    color: str
    opacity: float
    vertex_class: np.ndarray | None = None   # liver only: index into CONTACTS (+ FREE as last)
    info: dict = field(default_factory=dict)


class Case:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        ct = nib.load(self.folder / "ct.nii.gz")
        self.affine = ct.affine
        self.spacing = np.array(ct.header.get_zooms()[:3], float)
        self.ct = np.asarray(ct.dataobj)
        self._masks: dict[str, np.ndarray] = {}

    def mask(self, name: str) -> np.ndarray:
        if name not in self._masks:
            f = self.folder / "segmentations" / f"{name}.nii.gz"
            self._masks[name] = (np.asarray(nib.load(f).dataobj) > 0) if f.exists() else np.zeros(self.ct.shape, bool)
        return self._masks[name]

    def union(self, names) -> np.ndarray:
        out = np.zeros(self.ct.shape, bool)
        for n in names:
            out |= self.derived[n] if n.startswith("@") else self.mask(n)
        return out

    derived: dict[str, np.ndarray] = {}     # set per case: "@wall", "@diaphragm" (scene/wall.py)

    def body(self) -> np.ndarray:
        """Everything denser than air, minus the scanner table: the largest connected blob, holes filled per slice."""
        b = ndi.binary_opening(self.ct > BODY_HU, iterations=2)
        lab, n = ndi.label(b)
        b = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        for z in range(b.shape[2]):
            b[:, :, z] = ndi.binary_fill_holes(b[:, :, z])
        return b

    def to_world(self, ijk: np.ndarray) -> np.ndarray:
        return ijk @ self.affine[:3, :3].T + self.affine[:3, 3]


def mesh_from_mask(case: Case, mask: np.ndarray, max_triangles: int, smooth: float = 1.0):
    if not mask.any():
        return None
    idx = np.argwhere(mask)
    lo, hi = np.maximum(idx.min(0) - 3, 0), np.minimum(idx.max(0) + 4, mask.shape)
    sub = ndi.gaussian_filter(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32), smooth)
    v, f, _, _ = measure.marching_cubes(sub, 0.5)
    v = case.to_world(v + lo)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f[:, ::-1]))
    if len(f) > max_triangles:
        m = m.simplify_quadric_decimation(max_triangles)
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices), np.asarray(m.triangles)


def classify_liver_surface(case: Case, vertices_mm: np.ndarray) -> np.ndarray:
    """Nearest-contact class for each liver vertex (distance to each neighbour, in mm, via distance maps)."""
    ijk = np.round(np.linalg.solve(case.affine[:3, :3], (vertices_mm - case.affine[:3, 3]).T).T).astype(int)
    ijk = np.clip(ijk, 0, np.array(case.ct.shape) - 1)
    lo, hi = np.maximum(ijk.min(0) - 12, 0), np.minimum(ijk.max(0) + 13, case.ct.shape)
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    local = ijk - lo
    cls = np.full(len(vertices_mm), len(CONTACTS))
    for c, (_, names, reach, _) in enumerate(CONTACTS):
        m = case.union(names)[crop]
        if not m.any():
            continue
        d = ndi.distance_transform_edt(~m, sampling=case.spacing)[local[:, 0], local[:, 1], local[:, 2]]
        cls[(d <= reach) & (cls == len(CONTACTS))] = c        # first (highest-priority) class within reach wins
    return cls


def build(folder: Path) -> tuple[list[MeshData], dict]:
    from scene import wall as wall_mod
    case = Case(folder)
    meshes, summary = [], {"case": Path(folder).name, "spacing_mm": case.spacing.tolist(),
                           "shape": list(case.ct.shape)}
    w = wall_mod.derive(case)
    bones = case.union([n for n in wall_mod.WALL_STRUCTURES if not n.startswith(("autochthon", "iliopsoas", "gluteus"))])
    muscle_wall = w.wall & ~bones
    case.derived = {"@wall": w.wall, "@diaphragm": wall_mod.diaphragm_voxels(w.diaphragm_z, case.ct.shape)}
    from scene.slices import figure
    summary["_slices_png"] = figure(case, w)
    summary["volumes_ml"] = {k: round(float(m.sum() * case.spacing.prod() / 1000)) for k, m in
                             (("subcutaneous fat", w.subcutaneous_fat), ("body wall", w.wall),
                              ("abdominal cavity", w.abdomen))}
    for name, (masks, color, opacity, ntri) in GROUPS.items():
        m = case.union(masks)
        r = mesh_from_mask(case, m, ntri, smooth=1.0 if name != "ribs + sternum" else 0.7)
        if r is None:
            continue
        md = MeshData(name, r[0], r[1], color, opacity,
                      info={"volume_ml": round(float(m.sum() * case.spacing.prod() / 1000), 1)})
        if name == "liver":
            md.vertex_class = classify_liver_surface(case, md.vertices)
            tri_area = np.linalg.norm(np.cross(md.vertices[md.faces[:, 1]] - md.vertices[md.faces[:, 0]],
                                               md.vertices[md.faces[:, 2]] - md.vertices[md.faces[:, 0]]), axis=1) / 2
            face_cls = np.array([np.bincount(c, minlength=len(CONTACTS) + 1).argmax()
                                 for c in md.vertex_class[md.faces]])
            total = tri_area.sum()
            summary["liver_surface_cm2"] = round(float(total / 100), 1)
            summary["liver_contacts_percent"] = {
                (CONTACTS[i][0] if i < len(CONTACTS) else FREE[0]): round(float(tri_area[face_cls == i].sum() / total * 100), 1)
                for i in range(len(CONTACTS) + 1)}
        meshes.append(md)

    dv, df = wall_mod.diaphragm_mesh(case, w.diaphragm_z)
    meshes.append(MeshData("diaphragm", dv, df, "#5b9bc4", 0.55, info={"clip": True}))
    r = mesh_from_mask(case, muscle_wall, 40000, smooth=1.0)
    meshes.append(MeshData("body wall (muscle)", r[0], r[1], "#b5726a", 0.9, info={"clip": True}))
    body = case.body()
    r = mesh_from_mask(case, body, 30000, smooth=1.5)
    meshes.append(MeshData("skin", r[0], r[1], "#d9b8a0", 0.18, info={"clip": True}))
    for m in meshes:
        if m.name in ("ribs + sternum", "lungs", "heart"):
            m.info["clip"] = True
    edges = {ax: (bool(np.take(body, 0, axis=i).any()), bool(np.take(body, -1, axis=i).any()))
             for i, ax in enumerate("xyz")}
    liver_z = np.argwhere(case.mask("liver"))[:, 2]
    at_liver = body[:, :, liver_z.min():liver_z.max() + 1]
    summary["body_cut_by_scan_edge_at_liver_level"] = {
        "left/right": bool(at_liver[0].any() or at_liver[-1].any()),
        "back/front": bool(at_liver[:, 0].any() or at_liver[:, -1].any())}
    summary["body_touches_scan_edges"] = edges
    summary["structures_present"] = sorted(n.name[:-7] for n in (Path(folder) / "segmentations").glob("*.nii.gz")
                                           if case.mask(n.name[:-7]).any())
    return meshes, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or Path("out/scene") / f"{a.case.name}.html"
    meshes, summary = build(a.case)
    from scene.viewer import write_html
    write_html(out, meshes, summary, CONTACTS, FREE)
    summary.pop("_slices_png", None)
    (out.with_suffix(".json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "structures_present"}, indent=1))
    print(f"{len(summary['structures_present'])} structures present. Wrote {out}")


if __name__ == "__main__":
    main()
