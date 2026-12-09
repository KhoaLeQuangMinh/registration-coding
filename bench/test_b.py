"""Test B runner: every P2I-LReg in-vivo frame -> shared rigid step -> method -> scores (see bench/p2ilreg.py).

    python -m bench.test_b --root <folder with 01/, 02/, ...> [--patients 01 06] [--max-frames 3] [--device cpu]

Methods: 'rigid only' (the shared rigid step alone, the reference every method should beat) and the released
PIVOTS model. Writes per-frame rows (results.json) and a summary table (results.md).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import vtk
from vtk.util import numpy_support

from bench import p2ilreg, rigid

METRICS = ["dice_p2i", "cd_p2i", "dice", "cd_mm", "cd_view_mm"]


def surface_polydata(vertices: np.ndarray, faces: np.ndarray) -> vtk.vtkPolyData:
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(vertices, float), deep=True))
    poly.SetPoints(pts)
    cells = vtk.vtkCellArray()
    conn = np.c_[np.full(len(faces), 3), faces].astype(np.int64).ravel()
    cells.ImportLegacyFormat(numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    poly.SetPolys(cells)
    return poly


def versions() -> dict:
    import open3d, scipy, torch
    return {"open3d": open3d.__version__, "vtk": vtk.vtkVersion.GetVTKVersion(), "torch": torch.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__}


def summary(rows, method):
    sel = [r for r in rows if r["method"] == method]
    return {m: (float(np.nanmean([r[m] for r in sel])), float(np.nanstd([r[m] for r in sel]))) for m in METRICS}, \
        sum(not np.isnan(r["dice_p2i"]) for r in sel)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--patients", nargs="*")
    ap.add_argument("--max-frames", type=int, default=0, help="per patient, for quick checks (0 = all)")
    ap.add_argument("--out", type=Path, default=Path("out/bench/test_b"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-pivots", action="store_true")
    ap.add_argument("--rigid-from", type=Path, help="results.json whose saved rigid transforms to reuse instead of "
                    "recomputing (the reference run's), so every method gets bit-identical rigid inputs on any machine")
    ap.add_argument("--resume", type=Path, help="results.json of an earlier run: keep its frames, run only the rest")
    a = ap.parse_args()

    pivots = None
    if not a.no_pivots:
        from bench.pivots import Pivots
        pivots = Pivots(device=a.device)

    rows, pp_info, errors = [], {}, []
    if a.resume:
        old = json.load(open(a.resume))
        rows, pp_info = old["rows"], old["principal_points"]
        print(f"Resuming: {len({(r['patient'], r['frame']) for r in rows})} frames from {a.resume}", flush=True)
    done = {(r["patient"], r["frame"]) for r in rows}
    frozen = {}
    if a.rigid_from:
        frozen = {(r["patient"], r["frame"]): r for r in json.load(open(a.rigid_from))["rows"]
                  if r["method"] == "rigid only" and "rigid_transform" in r}
        print(f"Reusing {len(frozen)} rigid transforms from {a.rigid_from}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for case in p2ilreg.case_dirs(a.root):
        if a.patients and case.name not in a.patients:
            continue
        model = p2ilreg.load_model(case)
        names = list(p2ilreg.frame_names(case))
        if a.max_frames:
            names = names[:a.max_frames]
        for split, name in names:
            if (case.name, name) in done:
                continue
            t0 = time.time()
            try:
                frame = p2ilreg.load_frame(case, split, name)
            except Exception as e:                # recorded and reported, never silently dropped
                errors.append({"patient": case.name, "frame": name, "error": repr(e)})
                print(f"{case.name} {name}: FAILED to load: {e!r}", flush=True)
                continue
            pp_info[case.name] = {"calibrated": frame.K[:2, 2].round(1).tolist(),
                                  "cloud": frame.principal_point_cloud.round(1).tolist()}
            if (case.name, name) in frozen:
                f = frozen[(case.name, name)]
                rig = rigid.RigidResult(np.array(f["rigid_transform"]), f["rigid_fitness"], f["rigid_rmse_mm"] / 1000)
            elif frozen:
                raise SystemExit(f"{case.name}/{name} has no saved rigid transform in {a.rigid_from}")
            else:
                rig = rigid.align(model.samples, frame.target)
            V, S = rigid.apply(rig.transform, model.vertices), rigid.apply(rig.transform, model.samples)
            base = {"patient": case.name, "frame": name, "split": split, "rigid_fitness": rig.fitness,
                    "rigid_rmse_mm": rig.rmse_m * 1000, "target_points": len(frame.target)}
            rows.append({**base, "method": "rigid only", "rigid_transform": rig.transform.tolist(),
                         **p2ilreg.evaluate(frame, model, V, S)})
            if pivots is not None:
                for fix in (True, False):
                    pivots.fix_normals = fix
                    try:
                        deformation = pivots.register(surface_polydata(V, model.faces), frame.target)
                        scores = p2ilreg.evaluate(frame, model, deformation.apply(V), deformation.apply(S))
                    except IndexError as e:      # the released loader's normals bug can crash
                        scores = {**{m: float("nan") for m in METRICS}, "crash": str(e)}
                    rows.append({**base, "method": pivots.name, "preop_holes_closed": pivots.last_holes_filled,
                                 **scores})
            last = rows[-1]
            print(f"{case.name} {name:15s} rigid fit {rig.fitness:.2f} | " + " | ".join(
                f"{r['method'][:10]}: dice_p2i {r['dice_p2i']:5.1f} dice {r['dice']:5.1f} cd_p2i {r['cd_p2i']:5.2f} "
                f"cd {r['cd_mm']:5.1f}mm" for r in rows if r["patient"] == case.name and r["frame"] == name)
                + f" | {time.time() - t0:.0f}s", flush=True)
            json.dump({"versions": versions(), "rigid_from": str(a.rigid_from or ""), "rows": rows,
                       "principal_points": pp_info, "errors": errors},
                      open(a.out / "results.json", "w"), indent=1)

    methods = list(dict.fromkeys(r["method"] for r in rows))
    lines = ["# Test B: P2I-LReg in-vivo", "",
             f"Frames: {len({(r['patient'], r['frame']) for r in rows})} from {len({r['patient'] for r in rows})} "
             f"patients. Rigid step: FPFH + RANSAC + ICP (bench/rigid.py), shared by all methods.", "",
             "`dice_p2i`, `cd_p2i`: computed as Self-P2IR's tester computes them (comparable with the P2I-LReg paper; "
             "cd_p2i is 1000 x mean of SQUARED distances in m, not mm). `dice`, `cd_mm`, `cd_view_mm`: geometrically "
             "consistent versions (see bench/p2ilreg.py).", "",
             "| Method | Frames | Dice P2I (%) | CD P2I | Dice (%) | CD (mm) | CD visible (mm) |", "|---|---|---|---|---|---|---|"]
    for m in methods:
        s, n = summary(rows, m)
        lines.append(f"| {m} | {n} | " + " | ".join(f"{s[k][0]:.2f} ± {s[k][1]:.2f}" for k in METRICS) + " |")
    lines += ["", "Reference (P2I-LReg paper, Table II, five-fold): Self-P2IR Dice 78.89 ± 6.76, CD 2.97 ± 1.06; "
              "GeoTransformer 71.16 ± 6.46, 3.43 ± 0.96.", "", "Principal points (px), calibrated vs. used to build "
              "the clouds:", ""] + [f"- {p}: {v['calibrated']} vs {v['cloud']}" for p, v in pp_info.items()]
    if errors:
        lines += ["", f"Frames that could not be loaded ({len(errors)}):", ""] + [
            f"- {e['patient']}/{e['frame']}: {e['error']}" for e in errors]
    (a.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
