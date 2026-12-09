"""Test A (prototype, not for publication): our own synthetic samples, full 3D ground truth.

For each finished pipeline sample: preop = the undeformed liver surface, intraop = a noisy partial surface of the
deformed liver (two kinds: from a virtual camera, and a random patch), ground truth = how every tetrahedron
vertex actually moved (liver_volume_f1 - liver_volume_f0, same vertex order). Preop and intraop are already in
the same frame (no rigid step needed), as in the PIVOTS paper's synthetic test set.

Metrics, as defined in the PIVOTS paper (Sec. 4.2), over all volume vertices of a sample, in mm:
    PRD  = mean |true movement|                  (error if you predict no movement; the starting difficulty)
    MED  = mean |predicted - true movement|
    RMSE = sqrt(mean |predicted - true movement|^2)

    python -m bench.test_a --samples <pipeline data folder> [--out out/bench/test_a]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import vtk
from vtk.util import numpy_support

from bench.pivots import Pivots

INTRAOP_KINDS = {
    "camera": "liver_surface_partial_cam_noisy_f1.vtp",
    "random_patch": "liver_surface_partial_noisy_f1.vtp",
}
ADAPTER_MESHES = Path("dataset/adapter_out/p2ilreg_liver/meshes")


def read(path: Path):
    reader = {".vtk": vtk.vtkUnstructuredGridReader, ".vtp": vtk.vtkXMLPolyDataReader,
              ".stl": vtk.vtkSTLReader}[path.suffix]()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def points(mesh) -> np.ndarray:
    return numpy_support.vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)


def identify_liver(surface_points: np.ndarray) -> str:
    """Which source liver a sample used: the adapter mesh with the closest bounding-box size."""
    size = np.ptp(surface_points, axis=0) * 1000
    best, best_d = "?", np.inf
    for f in sorted(ADAPTER_MESHES.glob("*/liver.vtp")):
        d = np.abs(np.sort(np.ptp(points(read(f)), axis=0)) - np.sort(size)).sum()
        if d < best_d:
            best, best_d = f.parent.name, d
    return best


def errors(pred: np.ndarray, gt: np.ndarray) -> dict:
    e = np.linalg.norm(pred - gt, axis=1) * 1000
    return {"PRD": float(np.linalg.norm(gt, axis=1).mean() * 1000), "MED": float(e.mean()),
            "RMSE": float(np.sqrt((e ** 2).mean())), "max_error": float(e.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("out/bench/test_a"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    method = Pivots(device=a.device)
    rows = []
    for sample in sorted(p for p in a.samples.iterdir() if (p / "liver_volume_f1.vtk").exists()):
        v0, v1 = points(read(sample / "liver_volume_f0.vtk")), points(read(sample / "liver_volume_f1.vtk"))
        surface = read(sample / "liver_surface_f0.stl")
        liver = identify_liver(points(surface))
        for kind, fname in INTRAOP_KINDS.items():
            if not (sample / fname).exists():
                continue
            intraop = read(sample / fname)
            for fix in (True, False):
                method.fix_normals = fix
                try:
                    pred = method.register(surface, intraop).apply(v0) - v0
                    errs = errors(pred, v1 - v0)
                except IndexError as e:          # the released loader's normals bug can crash
                    errs = {"PRD": float(np.linalg.norm(v1 - v0, axis=1).mean() * 1000), "MED": float("nan"),
                            "RMSE": float("nan"), "max_error": float("nan"), "crash": str(e)}
                row = {"sample": sample.name, "liver": liver, "intraop": kind, "method": method.name,
                       "intraop_points": intraop.GetNumberOfPoints(), **errs}
                rows.append(row)
                print(f"{sample.name} liver {liver} {kind:12s} {method.name:24s} PRD {row['PRD']:5.1f}  "
                      f"MED {row['MED']:5.1f}  RMSE {row['RMSE']:5.1f}  max {row['max_error']:5.1f} mm")

    a.out.mkdir(parents=True, exist_ok=True)
    json.dump({"samples_folder": str(a.samples), "rows": rows}, open(a.out / "results.json", "w"), indent=2)
    lines = ["# Test A (prototype)", "", f"Samples: `{a.samples}`", "",
             "| Sample | Liver | Intraop | Method | PRD (mm) | MED (mm) | RMSE (mm) | Max (mm) |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['sample']} | {r['liver']} | {r['intraop']} | {r['method']} | {r['PRD']:.1f} | {r['MED']:.1f} | "
              f"{r['RMSE']:.1f} | {r['max_error']:.1f} |" for r in rows]
    for kind in INTRAOP_KINDS:
        for m in dict.fromkeys(r["method"] for r in rows):
            sel = [r for r in rows if r["intraop"] == kind and r["method"] == m]
            if sel:
                lines.append(f"| **mean** | | {kind} | {m} | {np.mean([r['PRD'] for r in sel]):.1f} | "
                             f"{np.nanmean([r['MED'] for r in sel]):.1f} ± {np.nanstd([r['MED'] for r in sel]):.1f} | "
                             f"{np.nanmean([r['RMSE'] for r in sel]):.1f} | |")
    (a.out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {a.out}/results.md")


if __name__ == "__main__":
    main()
