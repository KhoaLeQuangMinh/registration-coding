"""Gravity on the rebuilt liver, with collisions (SOFA): patient position (supine / head-up / left-side-down tilt) and
CO2 pneumoperitoneum. Run with SOFA's Python:

    ~/venvs/parsl312/bin/python -m scene.sim_gravity out/sim/s0050                          # supine (the check)
    ~/venvs/parsl312/bin/python -m scene.sim_gravity out/sim/s0050 --head-up 20 --left-down 10 --gas-ml 1500

Model (each piece is an assumption, written down so it can be replaced):
  liver         tetrahedral FEM (corotational), E 5 kPa, nu 0.45, 1060 kg/m3, pinned at the bare area (next to the IVC)
  walls         frictionless contact (Lagrange multipliers) between points on the liver surface and the boundary of the
                space it may occupy (scene/sim_prep.py): body wall, diaphragm and the other organs, held still
  surroundings  the mobile abdominal contents (bowel, stomach, fat) behave like a fluid of the density measured on the
                CT (meta.json: fluid_density). They push on the liver surface with hydrostatic pressure, so the liver
                is buoyed up: inside them it weighs (rho_liver - rho_fluid) / rho_liver of its weight, ~9% for s0050.
                Without this the liver sinks into the "free" space, which on CT is fat and soft tissue, not a void.
  CO2           gas collects at the top of the abdomen (top = against gravity). --gas-ml is how much of the original
                abdominal space it takes over from the mobile contents (the rest of the insufflated gas sits in the
                space made by the lifted wall). Liver surface above the gas level loses the fluid's support.
                The gas pressure itself acts all over and has no net effect; the wall lift is not simulated (the liver
                moves away from the wall under these loads, so a lifted wall would not touch it).

The CT already shows the liver under supine gravity, so every run here applies gravity on top of a loaded shape. The
supine run is the check (it should barely move); for the other positions, use the difference from the supine run:
CT + (run - supine) (scene/sim_report.py, scene/blend_gravity.py).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

G = 9.81
RAMP_S = 1.0
PIN_CLEAR_M = 0.010     # no contact points within this distance of a pinned node
PLUGINS = ["Sofa.Component.AnimationLoop", "Sofa.Component.Collision.Detection.Algorithm",
           "Sofa.Component.Collision.Detection.Intersection", "Sofa.Component.Collision.Geometry",
           "Sofa.Component.Collision.Response.Contact", "Sofa.Component.Constraint.Lagrangian.Correction",
           "Sofa.Component.Constraint.Lagrangian.Solver", "Sofa.Component.Constraint.Projective",
           "Sofa.Component.IO.Mesh", "Sofa.Component.LinearSolver.Direct", "Sofa.Component.Mapping.Linear",
           "Sofa.Component.Mass", "Sofa.Component.MechanicalLoad", "Sofa.Component.ODESolver.Backward",
           "Sofa.Component.SolidMechanics.FEM.Elastic", "Sofa.Component.SolidMechanics.Spring", "Sofa.Component.StateContainer",
           "Sofa.Component.Topology.Container.Constant", "Sofa.Component.Topology.Container.Dynamic",
           "Sofa.Component.LinearSystem"]


def gravity_direction(head_up_deg: float, left_down_deg: float) -> np.ndarray:
    """Unit gravity in the patient frame (RAS: x patient's right, y front, z head). Supine: straight to the back.
    Head-up (reverse Trendelenburg) tips it towards the feet; left-side-down tilt towards the patient's left."""
    t, f = np.radians(head_up_deg), np.radians(left_down_deg)
    return np.array([-np.cos(t) * np.sin(f), -np.cos(t) * np.cos(f), -np.sin(t)])


def gas_level(cavity_pts: np.ndarray, point_ml: float, up: np.ndarray, gas_ml: float) -> float:
    """Height (along up) of the gas / contents interface: gas_ml of the mobile contents lies above it."""
    h = np.sort(cavity_pts @ up)[::-1]
    k = int(round(gas_ml / point_ml))
    return float(h[min(max(k, 0), len(h) - 1)])


class Hydrostatic:
    """Pressure of the surrounding contents on the liver surface, as forces on the surface vertices.

    p = rho_f * g * (h_top - h) below the gas level, 0 above it (dry). The area-mean pressure is then removed: a
    uniform pressure on a closed surface has no net force and would only compress the liver, while the real
    background pressure (abdominal / CO2 pressure) is carried by its near-incompressibility."""

    def __init__(self, triangles: np.ndarray, x0: np.ndarray, rho_f: float, up: np.ndarray, level: float | None):
        a, b, c = (x0[triangles[:, i]] for i in range(3))
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:      # make normals point outwards
            triangles = triangles[:, ::-1]
        self.tri, self.rho, self.up, self.level = triangles, rho_f, up, level
        self.h_top = level if level is not None else float((x0 @ up).max())
        self.n = len(x0)

    def __call__(self, x: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
        a, b, c = (x[self.tri[:, i]] for i in range(3))
        an = 0.5 * np.cross(b - a, c - a)                 # area-weighted outward normal
        area = np.linalg.norm(an, axis=1)
        h = ((a + b + c) / 3) @ self.up
        wet = h <= self.h_top
        p = np.where(wet, self.rho * G * (self.h_top - h), 0.0)
        p -= (p * area).sum() / area.sum()
        f_face = -(p * scale)[:, None] * an                # pressure pushes inwards
        f = np.zeros((self.n, 3))
        for i in range(3):
            np.add.at(f, self.tri[:, i], f_face / 3)
        dry_v = np.ones(self.n, bool)
        for i in range(3):
            dry_v[self.tri[wet, i]] = False
        return f, dry_v


# Attachments (--ligaments): springs from the liver nodes in each region (scene/sim_prep.py: attachments.npz) to where
# they are on the CT. No human measurements of these stiffnesses exist (they are estimated per case in the literature,
# e.g. Nikolaev & Cotin 2020), so they are order-of-magnitude values from the tissue they are made of; vary them with
# --ligament-scale. Totals per region, N/m (spread over the region by area):
LIGAMENT_K = {
    "ivc": 5000.0,             # hepatic veins into the IVC: three short wide veins, ~E*A/L with E ~1 MPa (vein wall),
                               # A ~20 mm2, L ~10 mm -> ~2000 N/m each; 3x weight at the top where they join
    "right_triangular": 450.0,  # peritoneal double fold ~30 mm wide, ~20 mm long; membrane stiffness from the liver
    "left_triangular": 450.0,   # capsule's low-strain tensile response (~0.15 N/mm per width)
    "hepatoduodenal": 500.0,   # free edge of the lesser omentum with the portal vein, hepatic artery, bile duct
}
PER_AREA_K = {                 # N/m per m2 of contact = E / thickness of the soft layer
    "bare_area": 2500.0 / 0.0015,   # loose connective tissue (~2.5 kPa, fat-like) ~1.5 mm thick fusing liver to diaphragm
    "stomach": 1250.0 / 0.05,       # stomach: 1.25 kPa (human cadaver indentation), ~5 cm deep
    "kidney_fat": 2500.0 / 0.015,   # perirenal fat: shear ~0.75-0.92 kPa in vivo (MRE) -> E ~2.5 kPa, ~15 mm thick
}
BILATERAL = {"ivc", "bare_area"}    # fused / vessels: resist motion both ways; the rest only pull (or only push back)


class Attachments:
    """Springs to the CT position on the liver tetra nodes of each region. One-sided regions act only on the nodes
    that move along the region's direction (a ligament going taut, or the liver pressing into a soft neighbour).

    SOFA's RestShapeSpringsForceField is only consistent (force vs implicit stiffness) with ONE stiffness for all its
    points: per-point stiffness made the liver blow up (force and matrix disagree, so the springs act explicitly).
    So each group gets its own component with a uniform stiffness, and switching changes its point list instead."""

    def __init__(self, folder: Path, cut: set[str], scale: float, switching: bool = True):
        z = np.load(folder / "attachments.npz")
        self.switching = switching
        self.groups = []                       # (name, nodes, k per node, direction or None)
        for name in list(LIGAMENT_K) + list(PER_AREA_K):
            if name in cut:
                continue
            total = LIGAMENT_K[name] * scale if name in LIGAMENT_K else \
                PER_AREA_K[name] * float(z[f"{name}_area_m2"]) * (scale if name == "bare_area" else 1.0)
            nodes, w = z[f"{name}_nodes"], z[f"{name}_weights"]
            u = None if name in BILATERAL else z[f"{name}_dir"]
            # split by weight level (the IVC top, where the hepatic veins join, has 3x the weight per area)
            levels = np.round(w / np.median(w)).clip(1, None) if name == "ivc" else np.ones(len(w))
            for lev in np.unique(levels):
                m = levels == lev
                gname = name if len(np.unique(levels)) == 1 else f"{name}_{'upper' if lev > 1 else 'lower'}"
                self.groups.append((gname, nodes[m], total * w[m].sum() / m.sum(), None if u is None else u[m]))
        self.totals = {}
        for g, n, k, _ in self.groups:
            base = g.split("_upper")[0].split("_lower")[0]
            self.totals[base] = self.totals.get(base, 0.0) + k * len(n)

    def add_to(self, node):
        self.ff = [node.addObject("RestShapeSpringsForceField", name=f"att_{g}", points=n.tolist(), stiffness=[k])
                   for g, n, k, _ in self.groups]

    def update(self, x: np.ndarray, x0: np.ndarray):
        if not self.switching:
            return
        for ff, (g, nodes, k, u) in zip(self.ff, self.groups):
            if u is None:
                continue
            on = np.einsum("ij,ij->i", x[nodes] - x0[nodes], u) > 0
            if on.any():
                ff.points.value = nodes[on].tolist()
                ff.stiffness.value = [k]
            else:                                # nothing taut: keep one point with a negligible spring
                ff.points.value = [int(nodes[0])]
                ff.stiffness.value = [1e-9]


def contact_points(surface: np.ndarray, n: int) -> np.ndarray:
    """n liver surface points spread evenly (farthest-point sampling): the points that touch the container."""
    if n <= 0 or n >= len(surface):
        return surface
    pick = [0]
    d = np.linalg.norm(surface - surface[0], axis=1)
    for _ in range(n - 1):
        pick.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(surface - surface[pick[-1]], axis=1))
    return surface[pick]


def build(root, folder: Path, a):
    root.addObject("RequiredPlugin", pluginName=PLUGINS)
    root.gravity = [0, 0, 0]
    root.dt = a.dt
    root.addObject("FreeMotionAnimationLoop")
    root.addObject("BlockGaussSeidelConstraintSolver", maxIterations=a.iterations, tolerance=1e-6)
    if not a.no_collision:
        root.addObject("CollisionPipeline")
        root.addObject("BruteForceBroadPhase")
        root.addObject("BVHNarrowPhase")
        root.addObject("MinProximityIntersection", alarmDistance=0.003, contactDistance=0.0005)
        root.addObject("CollisionResponse", response="FrictionContactConstraint", responseParams="mu=0.0")

    liver = root.addChild("liver")
    liver.addObject("EulerImplicitSolver", rayleighMass=0.1, rayleighStiffness=0.1)
    liver.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
    liver.addObject("MeshGmshLoader", name="loader", filename=str(folder / "liver_volume.msh"))
    liver.addObject("TetrahedronSetTopologyContainer", name="topo", src="@loader")
    mo = liver.addObject("MechanicalObject", name="dofs", template="Vec3d")
    liver.addObject("MeshMatrixMass", massDensity=a.density)
    liver.addObject("TetrahedronFEMForceField", method="large", youngModulus=a.young, poissonRatio=a.poisson)
    att = None
    if a.ligaments:
        att = Attachments(folder, set(a.cut), a.ligament_scale, not a.no_switching)
        att.add_to(liver)
        pins = np.zeros(0, int)
    else:
        pins = np.load(folder / "pins.npy")
        liver.addObject("FixedProjectiveConstraint", indices=pins.tolist())
    liver.addObject("LinearSolverConstraintCorrection")

    surf = liver.addChild("surface")
    surf.addObject("MeshSTLLoader", name="loader", filename=str(folder / "liver_surface.stl"))
    topo = surf.addObject("MeshTopology", name="topo", src="@loader")
    smo = surf.addObject("MechanicalObject", name="dofs", template="Vec3d")
    cff = surf.addObject("ConstantForceField", name="hydrostatic", indices=[0], forces=[[0, 0, 0]])
    surf.addObject("BarycentricMapping")
    if not a.no_collision:
        # Contact is tested at n surface points against the container's triangles: the liver touches its neighbours
        # over ~80% of its surface, and testing every triangle / edge / vertex both ways is far too slow
        import meshio
        surf_pts = np.unique(meshio.read(folder / "liver_surface.stl").points, axis=0)
        # No contact points at the pinned bare area: they cannot move, so their contact constraint has zero
        # compliance and the solver divides by zero (it is held still anyway)
        excl = pins if not a.ligaments or not a.contact_near_ivc else np.zeros(0, int)
        if a.ligaments and not a.contact_near_ivc:
            excl = np.load(folder / "pins.npy")       # same IVC region: the liver wraps the IVC tightly there
        pinned = meshio.read(folder / "liver_volume.msh").points[excl]
        near_pin = np.array([len(excl) > 0 and np.linalg.norm(pinned - q, axis=1).min() < PIN_CLEAR_M
                             for q in surf_pts], dtype=bool)
        pts = contact_points(surf_pts[~near_pin], a.contact_points)
        cp = liver.addChild("contact")
        cp.addObject("MechanicalObject", name="dofs", template="Vec3d", position=pts.tolist())
        cp.addObject("PointCollisionModel")
        cp.addObject("BarycentricMapping")

        box = root.addChild("container")
        # with soft neighbours, their patches are taken out of the rigid container (sim_prep: container_rigid.stl)
        soft = a.ligaments and not {"stomach", "kidney_fat"} <= set(a.cut)
        box.addObject("MeshSTLLoader", name="loader",
                      filename=str(folder / ("container_rigid.stl" if soft else "container.stl")))
        box.addObject("MeshTopology", src="@loader")
        box.addObject("MechanicalObject", template="Vec3d")
        box.addObject("TriangleCollisionModel", moving=False, simulated=False, bothSide=True)
    return mo, smo, topo, cff, len(pins), att


def run(folder: Path, a) -> dict:
    import Sofa
    import Sofa.Simulation
    meta = json.loads((folder / "meta.json").read_text())
    g_dir = gravity_direction(a.head_up, a.left_down)
    up = -g_dir
    root = Sofa.Core.Node("root")
    mo, smo, topo, cff, n_pins, att = build(root, folder, a)
    Sofa.Simulation.init(root)
    if att is not None:
        print("attachments, total stiffness N/m:", {k: round(v) for k, v in att.totals.items()}, flush=True)
    x0 = np.array(mo.position.value)
    s0 = np.array(smo.position.value)
    level = None
    if a.gas_ml > 0:
        level = gas_level(np.load(folder / "cavity_points.npy").astype(float), meta["cavity_point_ml"], up, a.gas_ml)
    hydro = None
    if not a.no_fluid:
        hydro = Hydrostatic(np.array(topo.triangles.value, dtype=int), s0, meta["fluid_density"], up, level)
        cff.indices.value = list(range(len(s0)))
        cff.forces.value = np.zeros((len(s0), 3)).tolist()
    frames, times, maxd = [s0.copy()], [0.0], [0.0]
    t0 = time.time()
    steps = int(round(a.seconds / a.dt))
    dry = np.zeros(len(s0), bool)
    f = np.zeros((len(s0), 3))
    for k in range(1, steps + 1):
        t = k * a.dt
        ramp = min(1.0, t / RAMP_S)
        root.gravity = (G * ramp * g_dir).tolist()
        if hydro is not None:
            f, dry = hydro(np.array(smo.position.value), ramp)
            cff.forces.value = f.tolist()
        if att is not None:
            att.update(np.array(mo.position.value), x0)
        Sofa.Simulation.animate(root, a.dt)
        x = np.array(mo.position.value)
        if not np.isfinite(x).all():
            raise RuntimeError(f"simulation blew up at t={t:.2f}s")
        d = np.linalg.norm(x - x0, axis=1).max()
        if k % a.every == 0:
            frames.append(np.array(smo.position.value))
            times.append(t)
            maxd.append(float(d))
            v = np.linalg.norm(np.array(mo.velocity.value), axis=1).max()
            extra = ""
            if hydro is not None:
                weight = a.density * G * ramp * meta["liver_volume_ml"] * 1e-6
                extra = f", buoyancy {(f.sum(0) @ up) / max(weight, 1e-9):.2f} x weight, dry {dry.mean():.0%}"
            print(f"t={t:4.2f}s max displacement {d * 1000:6.2f} mm, max speed {v * 1000:6.2f} mm/s{extra} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            np.savez_compressed(folder / f"{a.name}.partial.npz", frames=np.array(frames), times=np.array(times),
                                max_mm=np.array(maxd) * 1000)
    x = np.array(mo.position.value)
    disp = np.linalg.norm(x - x0, axis=1) * 1000
    return {"frames": np.array(frames), "times": np.array(times), "max_mm": np.array(maxd) * 1000,
            "node_displacement_mm": disp, "n_pins": n_pins, "wall_s": time.time() - t0, "dry": dry,
            "gravity_dir": g_dir, "gas_level_m": np.nan if level is None else level}


def scenario_name(a) -> str:
    if a.name:
        return a.name
    parts = ["supine" if a.head_up == 0 and a.left_down == 0 else f"tilt{a.head_up:g}up{a.left_down:g}left"]
    if a.gas_ml > 0:
        parts.append(f"co2_{a.gas_ml:g}ml")
    if a.ligaments:
        parts.append("lig" + (f"x{a.ligament_scale:g}" if a.ligament_scale != 1 else "")
                     + "".join(f"-{c}" for c in sorted(a.cut)))
    if a.no_fluid:
        parts.append("no_fluid")
    if a.no_collision:
        parts.append("no_collision")
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--head-up", type=float, default=0.0, help="reverse Trendelenburg angle, degrees")
    ap.add_argument("--left-down", type=float, default=0.0, help="left-side-down tilt, degrees")
    ap.add_argument("--gas-ml", type=float, default=0.0, help="CO2 in the original abdominal space, ml (0: no CO2)")
    ap.add_argument("--no-fluid", action="store_true", help="no support from the surrounding contents")
    ap.add_argument("--ligaments", action="store_true",
                    help="anatomical attachments (IVC, bare area, triangular, hepatoduodenal) and soft stomach / "
                         "kidney fat, instead of pins at the IVC")
    ap.add_argument("--cut", nargs="*", default=[], choices=list(LIGAMENT_K) + list(PER_AREA_K),
                    help="attachments divided / left out (e.g. right_triangular bare_area after right mobilisation)")
    ap.add_argument("--no-switching", action="store_true", help="one-sided attachments act both ways")
    ap.add_argument("--contact-near-ivc", action="store_true", help="also test contact next to the IVC")
    ap.add_argument("--ligament-scale", type=float, default=1.0, help="multiply all ligament stiffnesses")
    ap.add_argument("--no-collision", action="store_true")
    ap.add_argument("--young", type=float, default=5000.0, help="Pa (in-vivo liver roughly 2-10 kPa)")
    ap.add_argument("--poisson", type=float, default=0.45)
    ap.add_argument("--density", type=float, default=1060.0)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=0.05, help="time step, s (only the settled shape matters)")
    ap.add_argument("--every", type=int, default=2, help="save a frame every N steps")
    ap.add_argument("--contact-points", type=int, default=1500, help="liver surface points tested for contact")
    ap.add_argument("--iterations", type=int, default=100, help="contact solver iterations per step")
    ap.add_argument("--name", help="output name (default from the scenario)")
    a = ap.parse_args()
    a.name = scenario_name(a)
    r = run(a.folder, a)
    np.savez_compressed(a.folder / f"{a.name}.npz", frames=r["frames"], times=r["times"], max_mm=r["max_mm"],
                        node_displacement_mm=r["node_displacement_mm"], dry=r["dry"], gravity_dir=r["gravity_dir"],
                        gas_level_m=r["gas_level_m"])
    (a.folder / f"{a.name}.partial.npz").unlink(missing_ok=True)
    d = r["node_displacement_mm"]
    summary = {"run": a.name, "head_up_deg": a.head_up, "left_down_deg": a.left_down, "gas_ml": a.gas_ml,
               "fluid": not a.no_fluid, "collision": not a.no_collision, "ligaments": a.ligaments, "cut": a.cut,
               "ligament_scale": a.ligament_scale, "dt": a.dt, "seconds": a.seconds,
               "contact_points": a.contact_points, "young_Pa": a.young, "poisson": a.poisson, "pins": r["n_pins"],
               "dry_surface_fraction": float(r["dry"].mean()),
               "final_max_mm": float(d.max()), "final_mean_mm": float(d.mean()),
               "final_p95_mm": float(np.percentile(d, 95)), "wall_time_s": round(r["wall_s"])}
    (a.folder / f"{a.name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
