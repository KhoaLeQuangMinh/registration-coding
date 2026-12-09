"""Summarise the gravity / position / CO2 runs of scene/sim_gravity.py for one case.

    python -m scene.sim_report dataset/totalsegmentator/s0050 [--sim out/sim/s0050]

For every run (out/sim/<case>/*.npz from sim_gravity):
  raw       displacement from the CT shape (gravity applied on top of the already loaded CT: the supine run is the
            check, and should be small)
  vs supine run - supine, per surface vertex: the change caused by the position / CO2, applied to the CT. This is the
            estimate used for the surgical position (it cancels the double-counted supine gravity to first order).
  leak      share of the liver surface that ended up more than 3 mm inside a neighbour (body wall, diaphragm, organs);
            the CT shape scores the same way, so compare with the 'CT' row
Writes report.json and report.md next to the runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from scene import wall as wall_mod
from scene.ct_scene import CONTACTS, FREE, GROUPS, Case, classify_liver_surface
from scene.sim_prep import NOT_OBSTACLES

AXES = (("right", "left"), ("front", "back"), ("head", "feet"))


def reference_name(run: str) -> str:
    """The supine run of the same model: 'supine' plus the run's ligament tag (e.g. supine_ligx3)."""
    lig = [p for p in run.split("_") if p.startswith("lig")]
    # cut ligaments are compared with the intact supine model: the CT was taken before anything was divided
    return "supine" + ("_" + lig[0].split("-")[0] if lig else "")


def direction_words(v: np.ndarray) -> str:
    return ", ".join(f"{abs(c):.1f} mm {AXES[i][0] if c > 0 else AXES[i][1]}" for i, c in enumerate(v)
                     if abs(c) >= 0.5) or "< 0.5 mm"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--sim", type=Path)
    a = ap.parse_args()
    sim = a.sim or Path("out/sim") / a.case.name
    meta = json.loads((sim / "meta.json").read_text())
    centre = np.array(meta["centre_mm"])
    runs = {p.stem: np.load(p) for p in sorted(sim.glob("*.npz")) if not p.stem.endswith(".partial")}
    runs = {k: r for k, r in runs.items() if "frames" in r.files}       # skip attachments.npz etc.

    case = Case(a.case)
    w = wall_mod.derive(case)
    case.derived = {"@wall": w.wall, "@diaphragm": wall_mod.diaphragm_voxels(w.diaphragm_z, case.ct.shape)}
    others = case.union([n for names, *_ in GROUPS.values() for n in names if n not in NOT_OBSTACLES]
                        + ["inferior_vena_cava", "portal_vein_and_splenic_vein", "adrenal_gland_right",
                           "adrenal_gland_left", "esophagus", "urinary_bladder"])
    allowed = case.mask("liver") | case.mask("gallbladder") | (w.abdomen & ~others & ~w.wall)
    outside = ndi.distance_transform_edt(~allowed, sampling=case.spacing)

    def leak(p_mm: np.ndarray) -> float:
        ijk = np.round(np.linalg.solve(case.affine[:3, :3], (p_mm - case.affine[:3, 3]).T).T).astype(int)
        ijk = np.clip(ijk, 0, np.array(allowed.shape) - 1)
        return float(np.mean(outside[tuple(ijk.T)] > 3.0))

    any_run = next(iter(runs.values()))
    ct = any_run["frames"][0] * 1000 + centre
    cls = classify_liver_surface(case, ct)
    names = [n for n, *_ in CONTACTS] + [FREE[0]]
    rows = [{"run": "CT", "leak": leak(ct)}]
    for name, r in runs.items():
        fin = r["frames"][-1] * 1000 + centre
        d = fin - ct
        row = {"run": name, "raw_max_mm": float(np.linalg.norm(d, axis=1).max()),
               "raw_mean_mm": float(np.linalg.norm(d, axis=1).mean()), "leak": leak(fin)}
        if "dry" in r.files:
            row["dry_surface"] = float(r["dry"].mean())
        ref = runs.get(reference_name(name))
        row["reference"] = reference_name(name)
        if ref is not None and name != reference_name(name) and len(r["frames"]) == len(ref["frames"]):
            s = (r["frames"][-1] - ref["frames"][-1]) * 1000
            n = np.linalg.norm(s, axis=1)
            row.update(vs_supine_max_mm=float(n.max()), vs_supine_mean_mm=float(n.mean()),
                       vs_supine_p95_mm=float(np.percentile(n, 95)), vs_supine_mean_vector=s.mean(0).tolist(),
                       vs_supine_leak=leak(ct + s),
                       by_region={names[k]: float(n[cls == k].mean()) for k in range(len(names)) if (cls == k).any()})
        rows.append(row)
    (sim / "report.json").write_text(json.dumps(rows, indent=1))

    md = ["| run | raw max / mean (mm) | leak > 3 mm | dry surface | vs supine max / mean / p95 (mm) | "
          "mean shift vs supine |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | " + (f"{r['raw_max_mm']:.1f} / {r['raw_mean_mm']:.1f}" if "raw_max_mm" in r else "")
                  + f" | {r['leak']:.1%} | " + (f"{r['dry_surface']:.0%}" if "dry_surface" in r else "") + " | "
                  + (f"{r['vs_supine_max_mm']:.1f} / {r['vs_supine_mean_mm']:.1f} / {r['vs_supine_p95_mm']:.1f}"
                     if "vs_supine_max_mm" in r else "") + " | "
                  + (direction_words(np.array(r["vs_supine_mean_vector"])) if "vs_supine_mean_vector" in r else "")
                  + " |")
    regions = [r for r in rows if "by_region" in r]
    if regions:
        md += ["", "Mean shift vs supine by liver region (mm):", "",
               "| region | " + " | ".join(r["run"] for r in regions) + " |",
               "|---|" + "---|" * len(regions)]
        for n in names:
            md.append(f"| {n} | " + " | ".join(f"{r['by_region'].get(n, float('nan')):.1f}" for r in regions) + " |")
    (sim / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
